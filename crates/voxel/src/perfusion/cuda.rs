//! The perfusion solve on a CUDA device: the CPU's preconditioned conjugate gradient
//! ([`super::cpu`]), its tissue vectors on the device.
//!
//! The conjugate gradient runs to the double precision tolerance: its vectors over the tissue are
//! on the device, a value per voxel of the grid, as are the operator's faces; its vectors over the
//! trees' nodes are on the host, as is the exact tree solve. Each operator application and each
//! preconditioner application moves only a value per well between them: the voxels' well links are
//! built once on the device from the balls in their compact table where the solve with it leaves a
//! tenth of the card free ([`CompactLinks`], `fitting_wells`), else found walking the bins of the
//! balls at each use (`kernels/wells.cu`); the flows into a voxel from its wells' nodes and each
//! well's sum over its voxels have the CPU's bits. The imbalance's check sums the magnitudes of the
//! tissue's rows and of the wells' couplings on the device in the CPU's order and downloads the two
//! sums.
//!
//! The finest level of the operator ([`FineArg`]) holds the faces' conductances in double, the
//! problem's, and recomputes each voxel's diagonal where a kernel reads it, from its faces, its
//! held tag and its wells' links, with the CPU's bits; but in single precision with wells the
//! multigrid reads it as `REAL` from a vector computed once where the budget has room for it
//! ([`keeps_diagonal`]), the same values without walking the links at every sweep. The iterate, the
//! residual and the operator's product are in double; the search direction and the
//! preconditioned residual in the precision's `REAL`. The preconditioner's V-cycle runs in `REAL`
//! with the CPU's rules (`kernels/multigrid.cu`): the finest level's smoother and residual read
//! the finest level ([`Coeffs::Fine`]), the coarse levels their own coefficients in `REAL`
//! ([`Coeffs::Coarse`]). Its finest right-hand side and iterate, the preconditioned residual,
//! share a vector with the operator's product ([`Gpu::shared`]), which no step needs at the same
//! time. In single precision the outer conjugate gradient, whose operator is that of the double
//! precision problem, refines the V-cycle's result to the double precision tolerance. The
//! right-hand side is 0 but at the free voxels beside the held faces, which alone hold it
//! ([`HeldVoxels`]).
//!
//! Every reduction on the device has a fixed shape (`kernels/vector.cu`) and every other kernel
//! writes each value from the same reads, so the solve is the same bit for bit on every run of
//! the same build on the same device; the host's parts run as on the CPU.

use std::sync::Arc;
use std::time::Instant;

use contracts::{Precision, VoxelWellLinks};
use cudarc::driver::{CudaFunction, DevicePtr, DeviceRepr, LaunchConfig, PushKernelArg, result};
use rayon::prelude::*;

use super::balance::{self, HeldFaces};
use super::cpu::{
    self, Convergence, MAX_ITERATIONS, Nodes, Pair, STAGNATION_FACTOR, STAGNATION_WINDOW,
};
use super::tree::TreeSolver;
use super::{BLOCK as SUM_BLOCK, FaceTerms, PerfusionSolution, Tolerances, VolumeSource};
use crate::cuda::download::download_staged;
use crate::cuda::memory::{
    Buffer, Released, device_perfusion_bytes, keeps_diagonal, perfusion_held, solve_bytes_with,
    solve_part, well_links_way,
};
use crate::cuda::scan::{SCAN, Scan, scan_items};
use crate::cuda::wells::{
    CompactLinks, DeviceWells, WellLinks, WellsArg, check_table, table_holds, wells_source,
};
use crate::cuda::{
    COARSEST_THREADS, CudaDevice, MULTIGRID, Module, REDUCE, Real, check_launch_dims, cuda_error,
    grid3, linear,
};
use crate::multigrid::{COARSEST_HALF_SWEEPS, SMOOTHING_SWEEPS, level_dims};
use crate::partition::{Slab, one_card_slab};
use crate::reduce::{LANES, brick_count};
use crate::{PerfusionProblem, VoxelError, WellSizes};

/// The source of the conjugate gradient's vectors and operator.
const VECTOR: &str = include_str!("../../kernels/vector.cu");

/// The source of the multigrid's finest level of the perfusion, after the multigrid's
/// ([`MULTIGRID`]).
const MULTIGRID_FINE: &str = include_str!("../../kernels/multigrid_fine.cu");

/// The threads of a block of the kernels over a vector.
const BLOCK: u32 = 256;

/// The threads of the block that combines the dot product's bricks in the fixed tree.
const TREE_THREADS: u32 = 1024;

/// The threads of a block of the magnitudes' sums, a lane per [`SUM_BLOCK`] voxels (`vector.cu`'s
/// `MAGNITUDE_THREADS`): few, so the sums spread over the device's multiprocessors.
const BLOCK_SUM_THREADS: u32 = 64;

/// The voxels of a block of the magnitudes' sums staged at a time (`vector.cu`'s
/// `MAGNITUDE_CHUNK`), of which the block is a multiple.
const MAGNITUDE_CHUNK: usize = 8;
const _: () = assert!(SUM_BLOCK.is_multiple_of(MAGNITUDE_CHUNK));

/// Launches the kernel `$f` with the launch configuration `$cfg` and the arguments `$arg`.
macro_rules! launch {
    ($device:expr, $f:expr, $cfg:expr, $($arg:expr),+ $(,)?) => {{
        let mut builder = $device.stream().launch_builder(&$f);
        $(builder.arg($arg);)+
        // SAFETY: the arguments match the kernel's parameters in number, type and order, and its
        // buffers hold every cell it reads and writes: the launch's grid covers the dims passed.
        unsafe { builder.launch($cfg) }
            .map(|_| ())
            .map_err(|e| cuda_error(concat!("the kernel ", stringify!($f)), e))
    }};
}

/// Launches the variant of the kernels `$variants` for the coefficients `$coeffs` of a level,
/// with the arguments `$pre`, then the coefficients (the finest level's [`FineArg`], or a coarse
/// level's diagonal and three faces), then `$post`.
macro_rules! launch_on {
    ($device:expr, $coeffs:expr, $variants:expr, $cfg:expr, [$($pre:expr),*], [$($post:expr),*]) => {
        match $coeffs {
            Coeffs::Fine(op) => launch!($device, $variants.fine, $cfg, $($pre,)* op, $($post),*),
            Coeffs::Coarse(c) => launch!(
                $device, $variants.coarse, $cfg, $($pre,)* &c.diag, &c.face[0], &c.face[1],
                &c.face[2], $($post),*
            ),
        }
    };
}

/// The two variants of a multigrid kernel: for the finest level ([`FineArg`]) and for a coarse
/// level, whose coefficients are `REAL`.
struct Variants {
    /// `<name>_fine`.
    fine: CudaFunction,
    /// `<name>`.
    coarse: CudaFunction,
}

/// The kernels of the solve. A `_real` kernel takes a vector in `REAL` where its namesake takes
/// it in double: the search direction or the preconditioned residual.
struct Kernels {
    /// `vector.cu`: the operator.
    apply: CudaFunction,
    /// The operator of a vector in `REAL`.
    apply_real: CudaFunction,
    /// `y += a x`.
    axpy: CudaFunction,
    /// `y += a x`, `x` in `REAL`.
    axpy_real: CudaFunction,
    /// `y = x + b y` in `REAL`.
    xpby_real: CudaFunction,
    /// `y = 0 - y`.
    negate: CudaFunction,
    /// The dot product's sums per brick of the grid.
    brick_dot: CudaFunction,
    /// The dot product's sums per brick of the grid, the second vector in `REAL`.
    brick_dot_real: CudaFunction,
    /// The dot product's bricks combined in the fixed tree.
    dot_tree: CudaFunction,
    /// The magnitudes of the tissue's rows of the residual, summed per block of voxels.
    magnitude_blocks: CudaFunction,
    /// A sum of values one after the other.
    sum_in_order: CudaFunction,
    /// The voxels' pressures from the unknowns'.
    pressures: CudaFunction,
    /// The values at the held faces' voxels.
    gather: CudaFunction,
    /// The right-hand side into the held faces' voxels.
    put_at: CudaFunction,
    /// The right-hand side added at the held faces' voxels.
    add_at: CudaFunction,
    /// `multigrid.cu`: the faces, held faces and wells of a coarse level.
    coarsen: Variants,
    /// The diagonal of a coarse level.
    coarse_diag: CudaFunction,
    /// The finest level's right-hand side.
    load_b: CudaFunction,
    /// The finest level's diagonal in `REAL`.
    store_diagonal: CudaFunction,
    /// A red-black half sweep.
    half_sweep: Variants,
    /// The residual restricted to the coarser level.
    residual_restrict: Variants,
    /// The coarse correction.
    prolong: Variants,
    /// The coarsest level's solve.
    coarsest: Variants,
}

impl Kernels {
    /// The kernels of the solve's `module` ([`perfusion_module`]).
    fn load(module: &Module) -> Result<Kernels, VoxelError> {
        let variants = |name: &str| -> Result<Variants, VoxelError> {
            Ok(Variants {
                fine: module.function(&format!("{name}_fine"))?,
                coarse: module.function(name)?,
            })
        };
        Ok(Kernels {
            apply: module.function("apply")?,
            apply_real: module.function("apply_real")?,
            axpy: module.function("axpy")?,
            axpy_real: module.function("axpy_real")?,
            xpby_real: module.function("xpby_real")?,
            negate: module.function("negate")?,
            brick_dot: module.function("brick_dot")?,
            brick_dot_real: module.function("brick_dot_real")?,
            dot_tree: module.function("dot_tree")?,
            magnitude_blocks: module.function("magnitude_blocks")?,
            sum_in_order: module.function("sum_in_order")?,
            pressures: module.function("pressures")?,
            gather: module.function("gather")?,
            put_at: module.function("put_at")?,
            add_at: module.function("add_at")?,
            coarsen: variants("coarsen")?,
            coarse_diag: module.function("coarse_diag")?,
            load_b: module.function("load_b")?,
            store_diagonal: module.function("store_diagonal")?,
            half_sweep: variants("half_sweep")?,
            residual_restrict: variants("residual_restrict")?,
            prolong: variants("prolong")?,
            coarsest: variants("coarsest")?,
        })
    }
}

/// The finest level of the operator as the kernels take it (`wells.cu`'s `Fine`): the device
/// addresses of the conductances of the voxels' faces towards `+x`, `+y` and `+z` in double (the
/// problem's), of the voxels' held tags (0 without held voxels), of their tissue fractions (0
/// without wells), of their well links' compact table (0 where the links are found walking the
/// bins) and of the diagonal in `REAL` (0 where the solve does not keep it, [`keeps_diagonal`]),
/// and the wells. Each voxel's diagonal is recomputed from them where it is not kept.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct FineArg {
    /// The faces' conductances.
    face: [u64; 3],
    /// The held tags, a byte per voxel.
    tags: u64,
    /// The voxels' samples in the lumen, a byte per voxel ([`crate::Fractions::lumen_samples`]),
    /// of which the tissue fractions follow.
    tissue: u64,
    /// Where each voxel's links start, and the end of the last ([`CompactLinks::start`]).
    start: u64,
    /// The entry of each link ([`CompactLinks::entry`]).
    entry: u64,
    /// The diagonal in `REAL`, which the multigrid reads.
    diagonal: u64,
    /// The wells.
    wells: WellsArg,
}

const _: () = assert!(std::mem::size_of::<FineArg>() == 136);
const _: () = assert!(std::mem::offset_of!(FineArg, wells) == 64);

// SAFETY: plain old data of the kernels' layout.
unsafe impl DeviceRepr for FineArg {}

/// The diagonal and the faces towards `+x`, `+y` and `+z` of a coarse level in `REAL`: device
/// addresses in [`Gpu::_coarse`].
#[derive(Debug, Clone, Copy)]
struct CoarseCoeffs {
    /// The diagonal, 0 where the cell is no unknown.
    diag: u64,
    /// The conductances to the neighbours, 0 on the faces that do not join two unknowns.
    face: [u64; 3],
}

/// The coefficients of a level, as its kernels take them.
#[derive(Clone, Copy)]
enum Coeffs<'a> {
    /// The finest level's: the operator's.
    Fine(&'a FineArg),
    /// A coarse level's.
    Coarse(&'a CoarseCoeffs),
}

/// A level of the multigrid on the device: its cells along each axis and the device addresses of
/// its iterate and right-hand side in `REAL`, the finest level's in the vector it shares with the
/// operator's product ([`Gpu::shared`]), a coarse level's in [`Gpu::_coarse`].
#[derive(Debug, Clone, Copy)]
struct Level {
    /// The cells along each axis.
    dims: [usize; 3],
    /// The iterate; the held faces' conductances while the coarse levels are built.
    x: u64,
    /// The right-hand side; the wells' conductances while the coarse levels are built.
    b: u64,
}

impl Level {
    /// The cells.
    fn cells(&self) -> usize {
        self.dims.iter().product()
    }
}

/// The dims of a level as the kernels' 32-bit arguments.
fn dims32(dims: [usize; 3]) -> [u32; 3] {
    dims.map(|n| n as u32)
}

/// `bytes` bytes at the device address `at` set to 0 on `device`'s stream.
fn zero(device: &CudaDevice, at: u64, bytes: usize) -> Result<(), VoxelError> {
    // SAFETY: the address and the bytes are those of a buffer the solve holds.
    unsafe { result::memset_d8_async(at, 0, bytes, device.stream().cu_stream()) }
        .map_err(|e| cuda_error("memset", e))
}

/// `bytes` bytes from the device address `from` to `to` on `device`'s stream.
fn copy_on_device(device: &CudaDevice, from: u64, to: u64, bytes: usize) -> Result<(), VoxelError> {
    // SAFETY: the addresses and the bytes are those of two buffers the solve holds, apart.
    unsafe { result::memcpy_dtod_async(to, from, bytes, device.stream().cu_stream()) }
        .map_err(|e| cuda_error("a copy on the device", e))
}

/// The module of the solve's kernels on `device` in `precision`: the wells' (`wells.cu`, after
/// `wells.cuh` and the scans), the conjugate gradient's (`vector.cu`) and the multigrid's
/// (`multigrid.cu`, its finest level from the operator through the wells' helpers in
/// `multigrid_fine.cu`).
///
/// Errors: [`VoxelError::Cuda`] where NVRTC or the driver fail.
fn perfusion_module(device: &CudaDevice, precision: Precision) -> Result<Arc<Module>, VoxelError> {
    let source = format!(
        "{REDUCE}\n{}\n{SCAN}\n{WELLS_KERNELS}\n{VECTOR}\n{MULTIGRID}\n{MULTIGRID_FINE}",
        wells_source()
    );
    let items = scan_items();
    device.module("perfusion", &source, precision, &[items.as_str()])
}

/// The kernels' source of the wells' terms and of the finest level of the operator, compiled per
/// precision with `--fmad=false` after `wells.cuh` ([`perfusion_module`]).
const WELLS_KERNELS: &str = include_str!("../../kernels/wells.cu");

/// The sums of `ball_sums` (`kernels/wells.cu`): the flows `sum g x_t` into the nodes.
const FLOW: u32 = 0;
/// The magnitudes `sum g (|x_n| + |x_t|)` of the couplings.
const MAGNITUDE: u32 = 1;
/// The flows `sum g (x_n - x_t)` out of the nodes.
const TERMINAL: u32 = 2;

/// The threads of a block of the wells' sums, a warp per ball: few, so the balls spread over the
/// device's multiprocessors.
const BALL_THREADS: u32 = 128;

/// The wells on the device ([`DeviceWells`]) with the voxels' tissue fractions their links'
/// conductances follow from, and a value per well to and from the host: the kernels read the
/// voxels' links from their compact table where the solve reads it, else find them walking the
/// bins of the balls; the balls' sums walk the balls.
struct Wells {
    /// The balls, their rows and bins.
    device: DeviceWells,
    /// The samples of each voxel in the lumen ([`crate::Fractions::lumen_samples`]), of which
    /// its tissue fraction follows.
    tissue: Buffer<u8>,
    /// The compact table of the voxels' links, where the solve keeps it ([`fitting_wells`]).
    links: Option<CompactLinks>,
    /// A value per well from the host: its node's.
    node: Buffer<f64>,
    /// A value per well to the host: its sum.
    sums: Buffer<f64>,
    /// The values of `node` on the host.
    host_node: Vec<f64>,
    /// The values of `sums` on the host.
    host_sums: Vec<f64>,
    /// The sums over each ball of a vector in double (`ball_sums`).
    ball_sums: CudaFunction,
    /// The sums over each ball of a vector in `REAL` (`ball_sums_real`).
    ball_sums_real: CudaFunction,
    /// The sums over each ball with their segments' sums, for the tests (`ball_parts`).
    ball_parts: CudaFunction,
}

impl Wells {
    /// The wells of `problem` on `device` with the kernels of the solve's `module`
    /// ([`perfusion_module`]), the voxels' links in their compact table with `links`; `None` where
    /// it has none.
    fn new(
        problem: &PerfusionProblem,
        device: &CudaDevice,
        module: &Module,
        links: bool,
    ) -> Result<Option<Wells>, VoxelError> {
        let Some(on_device) = DeviceWells::new(device, &problem.wells)? else {
            return Ok(None);
        };
        let n = problem.wells.len();
        let tissue = Buffer::from_host(device, problem.fractions.lumen_samples())?;
        let links = match links {
            true => Some(compact_links_of(
                problem, device, module, &on_device, &tissue,
            )?),
            false => None,
        };
        Ok(Some(Wells {
            device: on_device,
            tissue,
            links,
            node: Buffer::zeros(device, n)?,
            sums: Buffer::zeros(device, n)?,
            host_node: vec![0.0; n],
            host_sums: vec![0.0; n],
            ball_sums: module.function("ball_sums")?,
            ball_sums_real: module.function("ball_sums_real")?,
            ball_parts: module.function("ball_parts")?,
        }))
    }

    /// Each well's node's value of `x_n` (its absolute value with `abs`) to the device.
    fn upload_nodes(
        &mut self,
        device: &CudaDevice,
        problem: &PerfusionProblem,
        x_n: &[f64],
        abs: bool,
    ) -> Result<(), VoxelError> {
        for (value, well) in self.host_node.iter_mut().zip(problem.wells.wells()) {
            let x = x_n[well.node as usize];
            *value = if abs { x.abs() } else { x };
        }
        (device
            .stream()
            .memcpy_htod(&self.host_node, &mut self.node.slice))
        .map_err(|e| cuda_error("the wells' values to the device", e))
    }

    /// Each well's sum of the `mode` over its links of the voxels' values at the device address
    /// `x` (in `REAL` with `real`, else in double) into `sums` on the device, in the shape of
    /// every ball sum ([`crate::wells::ball_sum`]), with the nodes' values uploaded
    /// ([`Wells::upload_nodes`]): the CPU's sums ([`cpu::well_sums`], [`cpu::well_magnitude`],
    /// [`cpu::terminal_flows`]).
    fn sums_on_device(
        &mut self,
        device: &CudaDevice,
        (x, real): (u64, bool),
        mode: u32,
    ) -> Result<(), VoxelError> {
        let arg = self.device.arg(device.stream());
        let cfg = linear(self.host_sums.len() * 32, BALL_THREADS);
        let f = if real {
            &self.ball_sums_real
        } else {
            &self.ball_sums
        };
        launch!(
            device,
            *f,
            cfg,
            &arg,
            &self.tissue.slice,
            &x,
            &self.node.slice,
            &mode,
            &mut self.sums.slice
        )
    }

    /// Each well's sum of the `mode` ([`Wells::sums_on_device`]) into `host_sums`, waiting for
    /// them.
    fn sums(&mut self, device: &CudaDevice, x: (u64, bool), mode: u32) -> Result<(), VoxelError> {
        self.sums_on_device(device, x, mode)?;
        (device
            .stream()
            .memcpy_dtoh(&self.sums.slice, &mut self.host_sums))
        .map_err(|e| cuda_error("the wells' sums from the device", e))?;
        device.synchronize()
    }
}

/// The compact table of the well links of the voxels of `problem` ([`CompactLinks`]) with its
/// wells `wells` on `device` and the voxels' samples in the lumen `lumen`, built by the kernels of
/// the perfusion's module in `precision` ([`perfusion_module`], which a solve has compiled
/// already): each voxel's count, their 64-bit scan into the starts, each voxel's links' entries in
/// the order of the wells.
///
/// Errors: [`VoxelError::Capacity`] for more wells than a table holds ([`check_table`]);
/// [`VoxelError::Cuda`] where NVRTC, an allocation, a launch or a copy fails.
pub(crate) fn compact_links(
    problem: &PerfusionProblem,
    device: &CudaDevice,
    precision: Precision,
    wells: &DeviceWells,
    lumen: &Buffer<u8>,
) -> Result<CompactLinks, VoxelError> {
    let module = perfusion_module(device, precision)?;
    compact_links_of(problem, device, &module, wells, lumen)
}

/// The exclusive scan of the 64-bit `counts` on `device` with the scans of the perfusion's module
/// in double ([`Scan::run_wide`]): each count's start, and the total after the last, for the
/// tests ([`crate::testing::scan_wide`]).
///
/// Errors: [`VoxelError::Cuda`] where NVRTC, an allocation, a launch or a copy fails.
pub(crate) fn scan_wide(device: &CudaDevice, counts: &[u64]) -> Result<Vec<u64>, VoxelError> {
    let module = perfusion_module(device, Precision::Double)?;
    let mut values = counts.to_vec();
    values.push(0);
    let data = Buffer::from_host(device, &values)?;
    Scan::of(&module)?.run_wide(device, address(&data, device), values.len() as u64)?;
    (device.stream().memcpy_dtoh(&data.slice, &mut values))
        .map_err(|e| cuda_error("the scanned counts", e))?;
    device.synchronize()?;
    Ok(values)
}

/// [`compact_links`] with the kernels of `module`.
///
/// Errors: [`VoxelError::Capacity`] for more wells than a table holds ([`check_table`]);
/// [`VoxelError::Cuda`] where an allocation, a launch or a copy fails.
fn compact_links_of(
    problem: &PerfusionProblem,
    device: &CudaDevice,
    module: &Module,
    wells: &DeviceWells,
    lumen: &Buffer<u8>,
) -> Result<CompactLinks, VoxelError> {
    check_table(problem.wells.len() as u64)?;
    let dims = problem.grid.dims;
    let voxels = problem.grid.len();
    let [nx, ny, nz] = dims32(dims);
    let arg = wells.arg(device.stream());
    let start = Buffer::<u64>::zeros(device, voxels + 1)?;
    let (counts, fill) = (
        module.function("compact_counts")?,
        module.function("compact_fill")?,
    );
    let at = address(&start, device);
    launch!(
        device,
        counts,
        grid3(dims, false),
        &nx,
        &ny,
        &nz,
        &arg,
        &lumen.slice,
        &at
    )?;
    Scan::of(module)?.run_wide(device, at, voxels as u64 + 1)?;
    let mut total = [0u64];
    (device
        .stream()
        .memcpy_dtoh(&start.slice.slice(voxels..), &mut total))
    .map_err(|e| cuda_error("the count of the wells' links", e))?;
    device.synchronize()?;
    let links = usize::try_from(total[0])
        .map_err(|_| VoxelError::Cuda(format!("{} well links pass the host's words", total[0])))?;
    debug_assert_eq!(links as u64, problem.wells.sizes().links);
    let entry = Buffer::<u32>::zeros(device, links)?;
    let e = address(&entry, device);
    launch!(
        device,
        fill,
        grid3(dims, false),
        &nx,
        &ny,
        &nz,
        &arg,
        &lumen.slice,
        &at,
        &e
    )?;
    Ok(CompactLinks { start, entry })
}

/// Whether a solve whose wells have the counts `with` reads the voxels' well links from their
/// compact table, `needed` bytes with it and `without` bytes walking the bins, on a device of
/// `total` bytes of which `free` are free now (the CUDA context and every other process's memory
/// taken), as a run's solve chooses ([`WellLinks::Fit`]): the run's rule ([`well_links_way`])
/// where it has links and the table holds its wells ([`crate::cuda::wells::LINK_WELLS_MAX`]);
/// else the links are found walking the bins of the balls at each use, with the same bits.
pub(crate) fn takes_table(
    with: &WellSizes,
    needed: u64,
    without: u64,
    free: u64,
    total: u64,
) -> bool {
    let can_table = with.links > 0 && table_holds(with.wells);
    well_links_way(can_table, needed, without, free, total) == VoxelWellLinks::Table
}

/// Whether the solve of `problem` with the held faces' free voxels `held` in `precision` on
/// `device` reads the voxels' well links from their compact table ([`CompactLinks`],
/// [`crate::WellSizes::links`]), else finds them walking the balls' bins at each use, the way
/// `links` says: by [`WellLinks::Fit`] as [`takes_table`] says; the solve without the table checked
/// to fit first.
///
/// Errors: [`VoxelError::Memory`] where the solve does not fit even without the table, or with it
/// where `links` is [`WellLinks::Table`]; [`VoxelError::Capacity`] where `links` is
/// [`WellLinks::Table`] and the table does not hold the wells ([`check_table`]);
/// [`VoxelError::Cuda`] where the driver cannot tell the free memory.
fn fitting_wells(
    problem: &PerfusionProblem,
    device: &CudaDevice,
    held: Option<usize>,
    precision: Precision,
    links: WellLinks,
) -> Result<bool, VoxelError> {
    let with = problem.wells.sizes();
    let without = solve_bytes_with(problem, held, false, precision);
    device.ensure_fits(&solve_part(problem.phase), without)?;
    if links == WellLinks::Bins || with.links == 0 {
        return Ok(false);
    }
    let needed = solve_bytes_with(problem, held, true, precision);
    if links == WellLinks::Table {
        check_table(with.wells)?;
        device.ensure_fits(&solve_part(problem.phase), needed)?;
        return Ok(true);
    }
    let (free, total) = (device.free_memory()?, device.total_memory());
    let table = takes_table(&with, needed, without, free, total);
    let way = if table {
        "read from their compact table"
    } else {
        "found walking the bins of the balls"
    };
    log::info!(
        "perfusion on the GPU: the wells' {} links {way}: the solve takes {needed} bytes with \
         the table ({:.1} per voxel) of the {free} bytes free, the card {total}",
        with.links,
        needed as f64 / problem.grid.len().max(1) as f64,
    );
    Ok(table)
}

/// The device address of `buffer`'s values.
fn address<T>(buffer: &Buffer<T>, device: &CudaDevice) -> u64 {
    // The context does not track the streams' events (`CudaDevice::open`): the address alone.
    buffer.slice.device_ptr(device.stream()).0
}

/// The free voxels beside the held faces on the device: the right-hand side of the tissue, the flow
/// the held voxels drive into each with the free voxels at 0, is 0 at every other voxel, so it is
/// kept at them alone; and the imbalance reads their pressures, gathered there and downloaded
/// alone.
struct HeldVoxels {
    /// The voxels' positions inside the card's slab, those of [`HeldFaces::voxels`].
    cells: Buffer<u32>,
    /// The right-hand side at each cell of `cells` ([`FaceTerms::driven`]).
    rhs: Buffer<f64>,
    /// A pressure per cell of `cells`.
    values: Buffer<f64>,
    /// The values of `values` on the host.
    host: Vec<f64>,
}

impl HeldVoxels {
    /// The voxels `voxels` (their positions in the whole grid) of `problem` on the card's slab
    /// `slab` of `device`, by their positions inside the slab, with their right-hand side; `None`
    /// where there are none.
    ///
    /// # Panics
    ///
    /// Where a voxel lies outside the slab, or the slab passes 32-bit positions
    /// ([`Slab::fits_32_bits`], checked before the solve).
    fn new(
        device: &CudaDevice,
        problem: &PerfusionProblem,
        slab: &Slab,
        voxels: &[u64],
    ) -> Result<Option<HeldVoxels>, VoxelError> {
        if voxels.is_empty() {
            return Ok(None);
        }
        let local: Vec<u32> = (voxels.par_iter())
            .map(|&v| {
                slab.local(v)
                    .expect("a held face's voxel of the card's slab")
            })
            .collect();
        let rhs: Vec<f64> = (voxels.par_iter())
            .map(|&v| FaceTerms::of(problem, v as usize).driven)
            .collect();
        Ok(Some(HeldVoxels {
            cells: Buffer::from_host(device, &local)?,
            rhs: Buffer::from_host(device, &rhs)?,
            values: Buffer::zeros(device, voxels.len())?,
            host: vec![0.0; voxels.len()],
        }))
    }

    /// The values of `x` (a device address of a vector in double) at the cells, on the host.
    fn gather(&mut self, device: &CudaDevice, k: &Kernels, x: u64) -> Result<&[f64], VoxelError> {
        let m = self.host.len() as u32;
        let (cells, values) = (&self.cells.slice, &mut self.values.slice);
        launch!(
            device,
            k.gather,
            linear(m as usize, BLOCK),
            &m,
            cells,
            &x,
            values
        )?;
        (device
            .stream()
            .memcpy_dtoh(&self.values.slice, &mut self.host))
        .map_err(|e| cuda_error("the held faces' pressures from the device", e))?;
        device.synchronize()?;
        Ok(&self.host)
    }

    /// The right-hand side at the cells into the vector in double at the device address `y` by
    /// `kernel`: `put_at` sets it, `add_at` adds it.
    fn rhs_into(
        &self,
        device: &CudaDevice,
        kernel: &CudaFunction,
        y: u64,
    ) -> Result<(), VoxelError> {
        let m = self.host.len() as u32;
        launch!(
            device,
            *kernel,
            linear(m as usize, BLOCK),
            &m,
            &self.cells.slice,
            &self.rhs.slice,
            &y
        )
    }
}

/// The slots of the conjugate gradient's vectors: their parts over the nodes on the host by
/// slot, over the tissue on the device ([`Gpu::at`]).
const X: usize = 0;
/// The residual.
const R: usize = 1;
/// The preconditioned residual, in `REAL`: the finest level's iterate.
const Z: usize = 2;
/// The search direction, in `REAL`.
const P: usize = 3;
/// The operator times the search direction; the true residual where the solve checks it.
const Q: usize = 4;
/// The right-hand side, over the tissue at the held faces' voxels alone ([`HeldVoxels`]).
const B: usize = 5;

/// The element `i` of `v` and the element `j` mutably, `i != j`.
fn two<T>(v: &mut [T], i: usize, j: usize) -> (&T, &mut T) {
    assert_ne!(i, j, "two different slots");
    if i < j {
        let (a, b) = v.split_at_mut(j);
        (&a[i], &mut b[0])
    } else {
        let (a, b) = v.split_at_mut(i);
        (&b[0], &mut a[j])
    }
}

/// The solve on the device in the precision `R`.
struct Gpu<'a, R> {
    /// The problem.
    problem: &'a PerfusionProblem,
    /// The device.
    device: &'a CudaDevice,
    /// The kernels.
    k: Kernels,
    /// The nodes' block.
    nodes: Nodes,
    /// The trees' exact solve.
    tree: TreeSolver,
    /// The iterate's tissue part in double.
    x: Buffer<f64>,
    /// The residual's tissue part in double.
    r: Buffer<f64>,
    /// The search direction's tissue part in `REAL`.
    p: Buffer<R>,
    /// Two values of `REAL` per voxel: the operator's product in double (slot `Q`), or the finest
    /// level's right-hand side, then its iterate, the preconditioned residual (slot `Z`).
    shared: Buffer<R>,
    /// The conductances of the voxels' faces towards `+x`, `+y` and `+z`, the problem's.
    faces: [Buffer<f64>; 3],
    /// The voxels' held tags, where the problem has held voxels: held while the kernels read them
    /// at their address ([`FineArg::tags`]).
    _tags: Option<Buffer<u8>>,
    /// Every coarse level's iterate, right-hand side, diagonal and faces, one after the other:
    /// held while the kernels read them at their addresses ([`Level`], [`CoarseCoeffs`]).
    _coarse: Buffer<R>,
    /// The finest level's diagonal in `REAL`, where the solve keeps it ([`keeps_diagonal`]): held
    /// while the multigrid's kernels read it at its address ([`FineArg::diagonal`]).
    _diagonal: Option<Buffer<R>>,
    /// The multigrid's levels, the finest first.
    levels: Vec<Level>,
    /// The coefficients of the coarse levels, those of `levels[1..]`.
    coarse_coeffs: Vec<CoarseCoeffs>,
    /// The wells.
    wells: Option<Wells>,
    /// The finest level of the operator, as the kernels take it.
    fine: FineArg,
    /// The held faces, whose flows the imbalance sums.
    held_faces: HeldFaces,
    /// The free voxels of `held_faces` on the device.
    held_voxels: Option<HeldVoxels>,
    /// The volume source's flow into the domain, which the imbalance counts
    /// ([`PerfusionProblem::volume_source_total`]).
    source: f64,
    /// The right-hand side's tissue part in double where the problem has a volume source
    /// ([`PerfusionProblem::volume_source`]), which is not 0 at its voxels: the held voxels' driven
    /// flows plus the source, the CPU's ([`super::Tissue::rhs`]). Without a source the
    /// right-hand side is 0 but at the held faces' voxels ([`HeldVoxels`]).
    rhs: Option<Buffer<f64>>,
    /// The dot product's sums per brick of the grid ([`crate::reduce`]).
    partial: Buffer<f64>,
    /// The dot product.
    out: Buffer<f64>,
    /// The magnitudes of the tissue's rows summed per block of [`SUM_BLOCK`] voxels.
    blocks: Buffer<f64>,
    /// The magnitudes of the tissue's rows and of the wells' couplings.
    magnitudes: Buffer<f64>,
    /// The vectors' node parts, by slot.
    n: [Vec<f64>; 6],
    /// The right-hand side and the solution of a tree solve, a value per node.
    rhs_n: Vec<f64>,
    /// The first tree solve's node values.
    first_n: Vec<f64>,
}

/// The buffers of a solve kept on the device after it ([`solve_timed`]), of a value per voxel in
/// double: the voxels' pressures, those of the solution's [`PerfusionSolution::tissue_pa`], and
/// the problem's conductances of their faces ([`DevicePerfusion`]).
pub(crate) struct Kept {
    /// The voxels' pressures.
    pressure: Buffer<f64>,
    /// The conductances of the voxels' faces towards `+x`, `+y` and `+z`.
    faces: [Buffer<f64>; 3],
}

/// The wall times of a solve on the device in seconds ([`solve_timed`]).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Times {
    /// The system built and uploaded.
    pub(crate) setup: f64,
    /// The conjugate gradient's iterations.
    pub(crate) iterations: f64,
    /// The pressures downloaded and the solution on the host, the buffers freed.
    pub(crate) finish: f64,
}

/// The steady perfusion of `problem` on `device` in `precision`, converged at the residual and
/// imbalance of `tolerances` ([`super::solve_with`]).
///
/// The device memory the solve needs ([`crate::cuda::memory::solve_bytes`]) is checked against
/// the free memory before anything is read or allocated.
///
/// Errors: [`VoxelError::Capacity`] naming card 0 where the grid, the one card's slab, passes the
/// 32-bit positions inside a slab ([`crate::partition::SLAB_VOXELS_MAX`]), before anything is
/// read or allocated; [`VoxelError::Memory`] where the solve does not fit the device;
/// [`VoxelError::Cuda`] where the grid is too large for the kernels' launches or the driver or
/// NVRTC fail; and the errors of the CPU's solve.
pub(crate) fn solve(
    problem: &PerfusionProblem,
    device: &CudaDevice,
    precision: Precision,
    tolerances: &Tolerances,
) -> Result<PerfusionSolution, VoxelError> {
    let (solution, kept, _) = solve_timed(problem, device, precision, tolerances, WellLinks::Fit)?;
    drop(kept);
    device.synchronize()?;
    Ok(solution)
}

/// [`solve`] with the buffers it keeps on the device ([`Kept`]), every other buffer of the solve
/// freed, and its wall times; the voxels' well links come by as `links` says ([`fitting_wells`]),
/// with the same bits each way.
///
/// Errors: those of [`solve`].
pub(crate) fn solve_timed(
    problem: &PerfusionProblem,
    device: &CudaDevice,
    precision: Precision,
    tolerances: &Tolerances,
    links: WellLinks,
) -> Result<(PerfusionSolution, Kept, Times), VoxelError> {
    let slab = one_card_slab(problem.grid.dims)?;
    let faces = HeldFaces::new(problem);
    let held = (!problem.held_tag.is_empty()).then_some(faces.voxels.len());
    let links = fitting_wells(problem, device, held, precision, links)?;
    check_launch_dims(problem.grid.dims)?;
    let start = Instant::now();
    let mut times = Times::default();
    let solved = match precision {
        Precision::Single => {
            Gpu::<f32>::new(problem, device, &slab, faces, links).and_then(|gpu| {
                times.setup = start.elapsed().as_secs_f64();
                gpu.solve(tolerances, &mut times)
            })
        }
        Precision::Double => {
            Gpu::<f64>::new(problem, device, &slab, faces, links).and_then(|gpu| {
                times.setup = start.elapsed().as_secs_f64();
                gpu.solve(tolerances, &mut times)
            })
        }
    };
    // The buffers are freed into the driver's stream-ordered pool, which gives the memory back to
    // the device at the next synchronization: now, so the memory is free again once the solve
    // returns, but for the buffers kept.
    let freed = device.synchronize();
    let (mut solution, kept) = solved?;
    freed?;
    solution.well_links = (problem.wells.sizes().links > 0).then_some(match links {
        true => VoxelWellLinks::Table,
        false => VoxelWellLinks::Bins,
    });
    let all = start.elapsed().as_secs_f64();
    times.finish = all - times.setup - times.iterations;
    log::debug!("perfusion on the GPU in {precision:?}: {all:.3} s in all");
    Ok((solution, kept, times))
}

/// The imbalance of the flows and the magnitudes `S` at the pressures `x` of `problem` as the
/// solve on `device` checks them, in double ([`Gpu::check`]).
///
/// Errors: those of [`solve`] before its iterations.
pub(crate) fn check_at(
    problem: &PerfusionProblem,
    device: &CudaDevice,
    x: Pair,
) -> Result<(f64, f64), VoxelError> {
    let slab = one_card_slab(problem.grid.dims)?;
    let faces = HeldFaces::new(problem);
    let held = perfusion_held(problem);
    let links = fitting_wells(problem, device, held, Precision::Double, WellLinks::Fit)?;
    check_launch_dims(problem.grid.dims)?;
    let checked = Gpu::<f64>::new(problem, device, &slab, faces, links).and_then(|mut gpu| {
        upload(device, &x.t, &mut gpu.x)?;
        gpu.n[X] = x.n;
        gpu.check()
    });
    let freed = device.synchronize();
    let (balance, magnitude) = checked?;
    freed?;
    Ok((balance.imbalance, magnitude))
}

/// The perfusion of a problem on a CUDA device, what the transport's plan is built from on it
/// ([`crate::transport::DeviceFlows::build`]): the voxels' pressures and the conductances of their
/// faces towards `+x`, `+y` and `+z` in double on the device (the problem's, those to a held
/// voxel among them), and the nodes' pressures and the edges' and roots' flows on the host.
pub struct DevicePerfusion {
    /// The precision of the transport built from it.
    pub(crate) precision: Precision,
    /// The voxels of the grid.
    pub(crate) voxels: usize,
    /// The pressure of each voxel in Pa (NaN where it is no unknown).
    pub(crate) pressure: Buffer<f64>,
    /// The conductance of each voxel's face towards `+x`, `+y` and `+z`.
    pub(crate) conductance: [Buffer<f64>; 3],
    /// The pressure of each node in Pa.
    pub(crate) node_pa: Vec<f64>,
    /// The flow of each edge from its `a` to its `b`.
    pub(crate) edge_flow: Vec<f64>,
    /// The flow of each root into its node.
    pub(crate) root_flow: Vec<f64>,
    /// The volume source the flows carry ([`PerfusionSolution::volume_source`]), on the host:
    /// the build of the transport's flows uploads its voxels' bits for the while it computes each
    /// cell's source.
    pub(crate) volume_source: Option<VolumeSource>,
    /// The device memory of the buffers given back when they are dropped: the last field.
    _released: Released,
}

impl std::fmt::Debug for DevicePerfusion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DevicePerfusion")
            .field("precision", &self.precision)
            .field("voxels", &self.voxels)
            .field("nodes", &self.node_pa.len())
            .finish()
    }
}

impl DevicePerfusion {
    /// The perfusion `solution` of `problem` ([`super::solve`]) uploaded to `device`: its
    /// voxels' pressures and the problem's face conductances, with its volume source
    /// ([`PerfusionSolution::volume_source`]), for a transport in double precision
    /// ([`DevicePerfusion::with_precision`]).
    ///
    /// Errors: [`VoxelError::Contract`] for a solution that is not that of `problem` and a
    /// problem without its conductances (a run drops them after the solve);
    /// [`VoxelError::Cuda`] where an allocation or a copy fails.
    pub fn upload(
        problem: &PerfusionProblem,
        solution: &PerfusionSolution,
        device: &CudaDevice,
    ) -> Result<DevicePerfusion, VoxelError> {
        let [f0, f1, f2] = &problem.face_g;
        let kept = Kept {
            pressure: Buffer::from_host(device, &solution.tissue_pa)?,
            faces: [
                Buffer::from_host(device, f0)?,
                Buffer::from_host(device, f1)?,
                Buffer::from_host(device, f2)?,
            ],
        };
        device.synchronize()?;
        DevicePerfusion::of(problem, solution, kept, device)
    }

    /// The perfusion `solution` of `problem` whose voxels' pressures and the problem's face
    /// conductances are on `device` in the buffers `kept` (those of
    /// [`PerfusionSolution::tissue_pa`] and [`PerfusionProblem::face_g`]).
    ///
    /// Errors: those of [`DevicePerfusion::upload`].
    fn of(
        problem: &PerfusionProblem,
        solution: &PerfusionSolution,
        kept: Kept,
        device: &CudaDevice,
    ) -> Result<DevicePerfusion, VoxelError> {
        let Kept {
            pressure,
            faces: conductance,
        } = kept;
        let voxels = problem.grid.len();
        let graph = &problem.graph;
        let alike = solution.tissue_pa.len() == voxels
            && pressure.slice.len() == voxels.max(1)
            && conductance.iter().all(|c| c.slice.len() == voxels.max(1))
            && solution.node_pa.len() == graph.nodes.len()
            && solution.edge_flow.len() == graph.edges.len()
            && solution.root_flow.len() == graph.roots.len()
            && problem.face_g.iter().all(|g| g.len() == voxels);
        if !alike {
            return Err(VoxelError::Contract(contracts::ContractError::Invalid(
                "the perfusion solution is not that of the problem, or the problem has no face \
                 conductances: the lengths of its pressures, edge or root flows or of the \
                 conductances differ from the problem's voxels, nodes, edges and roots"
                    .into(),
            )));
        }
        Ok(DevicePerfusion {
            precision: Precision::Double,
            voxels,
            pressure,
            conductance,
            node_pa: solution.node_pa.clone(),
            edge_flow: solution.edge_flow.clone(),
            root_flow: solution.root_flow.clone(),
            volume_source: solution.volume_source.clone(),
            _released: Released(device.clone()),
        })
    }

    /// The perfusion for a transport in `precision`.
    pub fn with_precision(mut self, precision: Precision) -> DevicePerfusion {
        self.precision = precision;
        self
    }

    /// The precision of the transport built from it.
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// The device memory of its buffers in bytes: 32 per voxel.
    pub(crate) fn bytes(&self) -> u64 {
        device_perfusion_bytes(self.voxels as u64)
    }
}

/// The steady perfusion of `problem` on `device` in `precision` ([`solve`]) with its voxels'
/// pressures on the device, which it computed there, and the problem's face conductances the
/// solve's operator held ([`DevicePerfusion`]), its other buffers freed; the voxels' well links
/// come by as `links` says ([`fitting_wells`]), with the same bits each way.
///
/// Errors: those of [`solve`] and of [`DevicePerfusion::upload`].
pub(crate) fn solve_on_device(
    problem: &PerfusionProblem,
    device: &CudaDevice,
    precision: Precision,
    tolerances: &Tolerances,
    links: WellLinks,
) -> Result<(PerfusionSolution, DevicePerfusion), VoxelError> {
    let (solution, kept, _) = solve_timed(problem, device, precision, tolerances, links)?;
    let on_device =
        DevicePerfusion::of(problem, &solution, kept, device)?.with_precision(precision);
    Ok((solution, on_device))
}

/// `values` into `buffer` on `device`, as long as each other.
fn upload(device: &CudaDevice, values: &[f64], buffer: &mut Buffer<f64>) -> Result<(), VoxelError> {
    (device.stream().memcpy_htod(values, &mut buffer.slice))
        .map_err(|e| cuda_error("the problem's values to the device", e))
}

impl<'a, R: Real> Gpu<'a, R> {
    /// The system of `problem` on `device`, whose card holds the grid as its slab `slab`
    /// ([`one_card_slab`]), the voxels' well links in their compact table with `links`: the
    /// levels built, the vectors at 0.
    fn new(
        problem: &'a PerfusionProblem,
        device: &'a CudaDevice,
        slab: &Slab,
        held_faces: HeldFaces,
        links: bool,
    ) -> Result<Self, VoxelError> {
        let start = Instant::now();
        let tree = TreeSolver::new(&problem.graph, &cpu::held(problem), &problem.root_pa)?;
        let nodes = Nodes::new(problem);
        let module = perfusion_module(device, R::PRECISION)?;
        let k = Kernels::load(&module)?;
        let all = level_dims(problem.grid.dims);
        let voxels = problem.grid.len();
        let x = Buffer::zeros(device, voxels)?;
        let r = Buffer::zeros(device, voxels)?;
        let p = Buffer::zeros(device, voxels)?;
        let shared = Buffer::<R>::zeros(device, 2 * voxels)?;
        let [f0, f1, f2] = &problem.face_g;
        let faces = [
            Buffer::from_host(device, f0)?,
            Buffer::from_host(device, f1)?,
            Buffer::from_host(device, f2)?,
        ];
        let tags = match problem.held_tag.is_empty() {
            true => None,
            false => Some(Buffer::from_host(device, &problem.held_tag)?),
        };
        // Each coarse level's iterate, right-hand side, diagonal and faces, one after the other.
        let coarse_cells: usize = all[1..].iter().map(|d| d.iter().product::<usize>()).sum();
        let coarse = Buffer::<R>::zeros(device, 6 * coarse_cells)?;
        let size = std::mem::size_of::<R>() as u64;
        let shared_at = address(&shared, device);
        let mut levels = vec![Level {
            dims: all[0],
            x: shared_at + voxels as u64 * size,
            b: shared_at,
        }];
        let mut coarse_coeffs = Vec::new();
        let mut at = address(&coarse, device);
        for &dims in &all[1..] {
            let bytes = dims.iter().product::<usize>() as u64 * size;
            let array = |i: u64| at + i * bytes;
            levels.push(Level {
                dims,
                x: array(0),
                b: array(1),
            });
            coarse_coeffs.push(CoarseCoeffs {
                diag: array(2),
                face: [array(3), array(4), array(5)],
            });
            at += 6 * bytes;
        }
        let wells = Wells::new(problem, device, &module, links)?;
        let held_of = (!problem.held_tag.is_empty()).then_some(held_faces.voxels.len());
        let sizes = problem.wells.sizes();
        let source = problem.volume_source.is_some();
        let dims = problem.grid.dims;
        let diagonal = match keeps_diagonal(dims, &sizes, held_of, source, R::PRECISION) {
            true => Some(Buffer::<R>::zeros(device, voxels)?),
            false => None,
        };
        let mut fine = FineArg {
            face: faces.each_ref().map(|f| address(f, device)),
            tags: tags.as_ref().map_or(0, |t| address(t, device)),
            ..FineArg::default()
        };
        if let Some(w) = &wells {
            fine.tissue = address(&w.tissue, device);
            if let Some(links) = &w.links {
                fine.start = address(&links.start, device);
                fine.entry = address(&links.entry, device);
            }
            fine.wells = w.device.arg(device.stream());
        }
        if let Some(d) = &diagonal {
            let [nx, ny, nz] = dims32(problem.grid.dims);
            let cfg = grid3(problem.grid.dims, false);
            let at = address(d, device);
            launch!(device, k.store_diagonal, cfg, &nx, &ny, &nz, &fine, &at)?;
            fine.diagonal = at;
        }
        let held_voxels = HeldVoxels::new(device, problem, slab, &held_faces.voxels)?;
        let rhs = match problem.volume_source {
            Some(_) => {
                let rhs = super::tissue_rhs(problem, &cpu::well_diagonal(problem));
                Some(Buffer::from_host(device, &rhs)?)
            }
            None => None,
        };
        let nodes_len = problem.graph.nodes.len();
        let mut gpu = Gpu {
            problem,
            device,
            k,
            nodes,
            tree,
            x,
            r,
            p,
            shared,
            faces,
            _tags: tags,
            _coarse: coarse,
            _diagonal: diagonal,
            levels,
            coarse_coeffs,
            wells,
            fine,
            held_faces,
            held_voxels,
            source: problem.volume_source_total(),
            rhs,
            partial: Buffer::zeros(device, brick_count(problem.grid.dims).max(1))?,
            out: Buffer::zeros(device, 1)?,
            blocks: Buffer::zeros(device, voxels.div_ceil(SUM_BLOCK).max(1))?,
            magnitudes: Buffer::zeros(device, 2)?,
            n: std::array::from_fn(|_| vec![0.0; nodes_len]),
            rhs_n: vec![0.0; nodes_len],
            first_n: vec![0.0; nodes_len],
        };
        gpu.build()?;
        gpu.n[B].copy_from_slice(&gpu.nodes.rhs);
        // The solve holds all its buffers now: what the driver has left.
        device.synchronize()?;
        device.note_free_memory()?;
        log::debug!(
            "perfusion on the GPU: the system built in {:.3} s",
            start.elapsed().as_secs_f64()
        );
        Ok(gpu)
    }

    /// The coarse levels from the finest level of the operator ([`FineArg`]): each one's faces,
    /// and its held faces and wells, passed through its iterate and right-hand side, from which
    /// its diagonal; the iterates and right-hand sides left at 0.
    fn build(&mut self) -> Result<(), VoxelError> {
        let device = self.device;
        let k = &self.k;
        for l in 1..self.levels.len() {
            // The held voxels are cells of the finest level, beside the free voxels; on the
            // coarser levels the held faces lie inside the cells and scale as the faces.
            let held_scale: f64 = if l == 1 { 1.0 } else { 0.5 };
            let (fine, level) = (self.levels[l - 1], self.levels[l]);
            let [fx, fy, fz] = dims32(fine.dims);
            let [cx, cy, cz] = dims32(level.dims);
            let cfg = grid3(level.dims, false);
            let into = self.coarse_coeffs[l - 1];
            let [c0, c1, c2] = into.face;
            if l == 1 {
                launch!(
                    device,
                    k.coarsen.fine,
                    cfg,
                    &fx,
                    &fy,
                    &fz,
                    &cx,
                    &cy,
                    &cz,
                    &held_scale,
                    &self.fine,
                    &c0,
                    &c1,
                    &c2,
                    &level.x,
                    &level.b,
                )?;
            } else {
                let f = self.coarse_coeffs[l - 2].face;
                launch!(
                    device,
                    k.coarsen.coarse,
                    cfg,
                    &fx,
                    &fy,
                    &fz,
                    &cx,
                    &cy,
                    &cz,
                    &held_scale,
                    &f[0],
                    &f[1],
                    &f[2],
                    &fine.x,
                    &fine.b,
                    &c0,
                    &c1,
                    &c2,
                    &level.x,
                    &level.b,
                )?;
            }
            launch!(
                device,
                k.coarse_diag,
                cfg,
                &cx,
                &cy,
                &cz,
                &c0,
                &c1,
                &c2,
                &level.x,
                &level.b,
                &into.diag,
            )?;
        }
        let size = std::mem::size_of::<R>();
        for level in &self.levels[1..] {
            zero(device, level.x, level.cells() * size)?;
            zero(device, level.b, level.cells() * size)?;
        }
        Ok(())
    }

    /// The device address of the tissue part of the vector of `slot`, and whether its values are
    /// `REAL` (else double).
    fn at(&self, slot: usize) -> (u64, bool) {
        let device = self.device;
        match slot {
            X => (address(&self.x, device), false),
            R => (address(&self.r, device), false),
            Z => (self.levels[0].x, true),
            P => (address(&self.p, device), true),
            Q => (address(&self.shared, device), false),
            _ => panic!("slot {slot} is not on the device"),
        }
    }

    /// The voxels of the grid.
    fn voxels(&self) -> usize {
        self.problem.grid.len()
    }

    /// The right-hand side's tissue part into the vector in double at the device address `y`:
    /// with a volume source the whole of it ([`Gpu::rhs`]), else 0 and its values at the held
    /// faces' voxels.
    fn rhs_into(&self, y: u64) -> Result<(), VoxelError> {
        if let Some(rhs) = &self.rhs {
            return copy_on_device(self.device, address(rhs, self.device), y, 8 * self.voxels());
        }
        zero(self.device, y, 8 * self.voxels())?;
        match &self.held_voxels {
            Some(held) => held.rhs_into(self.device, &self.k.put_at, y),
            None => Ok(()),
        }
    }

    /// The dot product of the vectors in slots `a` and `b`, at most one of them in `REAL`: the
    /// tissue's part on the device, a plain sum per brick of the grid combined in the fixed tree
    /// ([`crate::reduce`]), then the nodes' on the host.
    fn dot(&mut self, a: usize, b: usize) -> Result<f64, VoxelError> {
        let (first, second) = (self.at(a), self.at(b));
        // A product's factors swap with the same bits: the vector in `REAL` second.
        let ((ta, _), (tb, real)) = match (first.1, second.1) {
            (true, true) => panic!("a dot product of two vectors in REAL"),
            (true, false) => (second, first),
            _ => (first, second),
        };
        let brick_dot = if real {
            &self.k.brick_dot_real
        } else {
            &self.k.brick_dot
        };
        let kernels = [brick_dot, &self.k.dot_tree];
        let dims = self.problem.grid.dims;
        let scratch = (&mut self.partial, &mut self.out);
        let tissue = grid_dot(self.device, kernels, dims, [ta, tb], scratch)?;
        Ok(tissue + cpu::dot(&self.n[a], &self.n[b]))
    }

    /// `slot y += alpha slot x`, `y` in double.
    fn add_scaled(&mut self, alpha: f64, x: usize, y: usize) -> Result<(), VoxelError> {
        let n = self.voxels() as u64;
        let ((tx, real), (ty, y_real)) = (self.at(x), self.at(y));
        assert!(!y_real, "slot {y} in double");
        let axpy = if real {
            &self.k.axpy_real
        } else {
            &self.k.axpy
        };
        let cfg = linear(n as usize, BLOCK);
        launch!(self.device, *axpy, cfg, &n, &alpha, &tx, &ty)?;
        let (nx, ny) = two(&mut self.n, x, y);
        (ny.par_iter_mut().zip(nx.par_iter())).for_each(|(a, b)| *a += alpha * b);
        Ok(())
    }

    /// The search direction from the preconditioned residual: `slot P = slot Z + beta slot P`, in
    /// `REAL`.
    fn update_direction(&mut self, beta: f64) -> Result<(), VoxelError> {
        let n = self.voxels() as u64;
        let ((tz, _), (tp, _)) = (self.at(Z), self.at(P));
        let cfg = linear(n as usize, BLOCK);
        launch!(self.device, self.k.xpby_real, cfg, &n, &tz, &beta, &tp)?;
        let (nz, np) = two(&mut self.n, Z, P);
        (np.par_iter_mut().zip(nz.par_iter())).for_each(|(a, b)| *a = b + beta * *a);
        Ok(())
    }

    /// `slot y = slot x`, the two of one type.
    fn copy(&mut self, x: usize, y: usize) -> Result<(), VoxelError> {
        let ((tx, real), (ty, y_real)) = (self.at(x), self.at(y));
        assert_eq!(real, y_real, "slots {x} and {y} of one type");
        let size = if real { std::mem::size_of::<R>() } else { 8 };
        copy_on_device(self.device, tx, ty, size * self.voxels())?;
        let (nx, ny) = two(&mut self.n, x, y);
        ny.copy_from_slice(nx);
        Ok(())
    }

    /// `slot Q = A slot x`.
    fn apply(&mut self, x: usize) -> Result<(), VoxelError> {
        let device = self.device;
        let mut node = 0;
        if let Some(wells) = &mut self.wells {
            wells.upload_nodes(device, self.problem, &self.n[x], false)?;
            node = address(&wells.node, device);
        }
        let dims = self.problem.grid.dims;
        let [nx, ny, nz] = dims32(dims);
        let ((tx, real), (ty, _)) = (self.at(x), self.at(Q));
        let apply = if real {
            &self.k.apply_real
        } else {
            &self.k.apply
        };
        launch!(
            device,
            *apply,
            grid3(dims, false),
            &nx,
            &ny,
            &nz,
            &self.fine,
            &tx,
            &node,
            &ty,
        )?;
        if let Some(wells) = &mut self.wells {
            wells.sums(device, (tx, real), FLOW)?;
        }
        let (nx, ny) = two(&mut self.n, x, Q);
        self.nodes.apply(nx, ny);
        if let Some(wells) = &self.wells {
            for (well, sum) in self.problem.wells.wells().iter().zip(&wells.host_sums) {
                ny[well.node as usize] -= sum;
            }
        }
        Ok(())
    }

    /// `slot Z = M^-1 slot R`: a tree solve, the V-cycle of the tissue, a tree solve. The V-cycle's
    /// finest right-hand side and iterate are in the memory of slot `Q`.
    fn precondition(&mut self) -> Result<(), VoxelError> {
        let device = self.device;
        let has_nodes = !self.n[R].is_empty();
        if has_nodes {
            self.rhs_n.copy_from_slice(&self.n[R]);
            self.tree.solve_in_place(&mut self.rhs_n, &mut self.first_n);
        }
        let mut node = 0;
        if let Some(wells) = &mut self.wells {
            wells.upload_nodes(device, self.problem, &self.first_n, false)?;
            node = address(&wells.node, device);
        }
        let dims = self.problem.grid.dims;
        let [nx, ny, nz] = dims32(dims);
        let (tr, _) = self.at(R);
        let level = self.levels[0];
        launch!(
            device,
            self.k.load_b,
            grid3(dims, false),
            &nx,
            &ny,
            &nz,
            &self.fine,
            &tr,
            &node,
            &level.b
        )?;
        zero(device, level.x, level.cells() * std::mem::size_of::<R>())?;
        let size = std::mem::size_of::<R>();
        cycle(
            device,
            &self.k,
            &self.fine,
            &self.coarse_coeffs,
            &self.levels,
            0,
            size,
        )?;
        if has_nodes {
            self.rhs_n.copy_from_slice(&self.n[R]);
            if let Some(wells) = &mut self.wells {
                wells.sums(device, (level.x, true), FLOW)?;
                for (well, sum) in self.problem.wells.wells().iter().zip(&wells.host_sums) {
                    self.rhs_n[well.node as usize] += sum;
                }
            }
            self.tree.solve_in_place(&mut self.rhs_n, &mut self.n[Z]);
        }
        Ok(())
    }

    /// `S = sum_i (|A| |x| + |b|)_i` over the unknowns at the pressures of slot `X`
    /// ([`super::Tolerances`]) with the CPU's bits ([`cpu::check_at`]): the tissue's rows summed
    /// on the device in the CPU's blocks and order (the right-hand side's tissue part in the
    /// memory of slot `Q`), the wells' couplings there per well and over the wells in their
    /// order, both downloaded at once; the nodes' rows on the host, as on the CPU.
    fn magnitude(&mut self) -> Result<f64, VoxelError> {
        let device = self.device;
        let dims = self.problem.grid.dims;
        let [nx, ny, nz] = dims32(dims);
        let block = SUM_BLOCK as u32;
        let blocks = self.blocks.slice.len();
        let ((tx, _), (tb, _)) = (self.at(X), self.at(Q));
        self.rhs_into(tb)?;
        launch!(
            device,
            self.k.magnitude_blocks,
            linear(blocks, BLOCK_SUM_THREADS),
            &nx,
            &ny,
            &nz,
            &block,
            &self.fine,
            &tx,
            &tb,
            &mut self.blocks.slice,
        )?;
        let at = address(&self.magnitudes, device);
        // From -0, as `Iterator::sum` adds the blocks' sums (`super::sum_blocks`).
        self.sum_in_order(address(&self.blocks, device), blocks as u64, -0.0, at)?;
        let mut magnitudes = [0.0; 2];
        if let Some(wells) = &mut self.wells {
            wells.upload_nodes(device, self.problem, &self.n[X], true)?;
            wells.sums_on_device(device, (tx, false), MAGNITUDE)?;
            let n = wells.host_sums.len() as u64;
            let sums = address(&wells.sums, device);
            self.sum_in_order(sums, n, 0.0, at + 8)?;
        }
        (device
            .stream()
            .memcpy_dtoh(&self.magnitudes.slice, &mut magnitudes))
        .map_err(|e| cuda_error("the magnitudes from the device", e))?;
        device.synchronize()?;
        let [tissue, wells] = magnitudes;
        let nodes = self.nodes.magnitude(&self.n[X], &self.n[B]);
        // Without wells the CPU adds its wells' sum of none, 0.
        let wells = if self.wells.is_some() { wells } else { 0.0 };
        Ok(tissue + nodes + wells)
    }

    /// The `n` values at the device address `a` added one after the other from `start` into the
    /// device address `out` ([`cpu::well_magnitude`], [`super::sum_blocks`]).
    fn sum_in_order(&self, a: u64, n: u64, start: f64, out: u64) -> Result<(), VoxelError> {
        let one = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        launch!(self.device, self.k.sum_in_order, one, &a, &n, &start, &out)
    }

    /// The balance of the flows with the pressures of slot `X` and the magnitudes `S` there,
    /// with the CPU's bits ([`cpu::check_at`]): the pressures of the held faces' voxels gathered
    /// on the device and downloaded alone, the magnitudes summed on the device
    /// ([`Gpu::magnitude`]).
    fn check(&mut self) -> Result<(balance::Balance, f64), VoxelError> {
        let (tx, _) = self.at(X);
        let pressures = match &mut self.held_voxels {
            Some(held) => held.gather(self.device, &self.k, tx)?,
            None => &[],
        };
        let (faces, source) = (&self.held_faces, self.source);
        let balance = balance::balance(self.problem, faces, source, &self.n[X], pressures);
        Ok((balance, self.magnitude()?))
    }

    /// The imbalance of the flows with the pressures of slot `X` and its tolerance of
    /// `tolerances` ([`Gpu::check`]).
    fn imbalance(&mut self, tolerances: &Tolerances) -> Result<(f64, f64), VoxelError> {
        let (balance, magnitude) = self.check()?;
        Ok((
            balance.imbalance,
            tolerances.imbalance_for(balance.inflow, magnitude)?,
        ))
    }

    /// The true relative residual `|b - A x| / |b|` of slot `X` into slot `Q`: `A x` there,
    /// negated, the right-hand side added (with a volume source the whole of it, else at the held
    /// faces' voxels, 0 elsewhere), with the bits of `b + (-1) A x`.
    fn true_residual(&mut self, b_norm: f64) -> Result<f64, VoxelError> {
        self.apply(X)?;
        let n = self.voxels() as u64;
        let (tq, _) = self.at(Q);
        launch!(
            self.device,
            self.k.negate,
            linear(n as usize, BLOCK),
            &n,
            &tq
        )?;
        if let Some(rhs) = &self.rhs {
            // `-A x + 1 b`: the bits of `b + (-1) A x`, the sum commutes.
            let one = 1.0f64;
            let cfg = linear(n as usize, BLOCK);
            let tb = address(rhs, self.device);
            launch!(self.device, self.k.axpy, cfg, &n, &one, &tb, &tq)?;
        } else if let Some(held) = &self.held_voxels {
            held.rhs_into(self.device, &self.k.add_at, tq)?;
        }
        let (nb, nq) = two(&mut self.n, B, Q);
        (nq.par_iter_mut().zip(nb.par_iter())).for_each(|(q, b)| *q = b + -1.0 * *q);
        Ok(self.dot(Q, Q)?.sqrt() / b_norm)
    }

    /// The error of a conjugate gradient that `what` at the iterate of slot `X`, with its true
    /// relative residual (past the residual's convergence the recurrence's departs from it),
    /// computed into slot `Q`, which the error ends the use of.
    fn failure(&mut self, what: String, b_norm: f64, tolerances: &Tolerances) -> VoxelError {
        let residual = match self.true_residual(b_norm) {
            Ok(residual) => residual,
            Err(e) => return e,
        };
        match self.imbalance(tolerances) {
            Ok((imbalance, tolerance)) => VoxelError::Solver(format!(
                "the perfusion's conjugate gradient on the GPU {what}: relative residual \
                 {residual:e}, imbalance {imbalance:e}, tolerance {:e}, imbalance tolerance \
                 {tolerance:e}",
                tolerances.residual
            )),
            Err(e) => e,
        }
    }

    /// The conjugate gradient of the CPU's solve ([`cpu::solve`]) on the device.
    ///
    /// As on the CPU, the imbalance is checked only where the true residual is within the
    /// tolerance, and then on the host from the pressures of the held faces' voxels alone,
    /// gathered on the device ([`HeldVoxels`]). From then on every iteration checks both while
    /// the imbalance falls, until [`cpu::IMBALANCE_ITERATIONS`] iterations have not lowered it
    /// below 0.9 times its lowest ([`Convergence`]), the recurrence's residual replaced by the
    /// true one only at the end of a window. The pressures of every voxel are downloaded once,
    /// for the solution.
    fn solve(
        mut self,
        tolerances: &Tolerances,
        times: &mut Times,
    ) -> Result<(PerfusionSolution, Kept), VoxelError> {
        let rtol = tolerances.residual;
        let mut imbalance_tolerance = tolerances.imbalance;
        let start = Instant::now();
        // The residual at the iterate 0: the right-hand side.
        let (tr, _) = self.at(R);
        self.rhs_into(tr)?;
        let (nb, nr) = two(&mut self.n, B, R);
        nr.copy_from_slice(nb);
        let b_norm = self.dot(R, R)?.sqrt();
        let mut iterations = 0;
        let mut residual = 0.0;
        if b_norm > 0.0 {
            self.precondition()?;
            self.copy(Z, P)?;
            let mut rz = self.dot(R, Z)?;
            // The true relative residual at the start of the current window.
            let mut window_start = 1.0;
            let mut convergence = Convergence::default();
            loop {
                iterations += 1;
                self.apply(P)?;
                let pq = self.dot(P, Q)?;
                if !(pq > 0.0 && pq.is_finite()) {
                    let what = format!("broke down at iteration {iterations} (p A p = {pq:e})");
                    return Err(self.failure(what, b_norm, tolerances));
                }
                let alpha = rz / pq;
                self.add_scaled(alpha, P, X)?;
                self.add_scaled(-alpha, Q, R)?;
                let window_end = iterations % STAGNATION_WINDOW == 0;
                let recurrence = self.dot(R, R)?.sqrt();
                let converged = convergence.residual_converged();
                if recurrence <= rtol * b_norm || window_end || converged {
                    // The true residual into `Q`; it replaces the recurrence's as on the CPU.
                    residual = self.true_residual(b_norm)?;
                    if window_end || !converged {
                        self.copy(Q, R)?;
                    }
                    let balance = if residual <= rtol {
                        Some(self.imbalance(tolerances)?)
                    } else {
                        None
                    };
                    log::debug!(
                        "perfusion on the GPU, iteration {iterations}: recurrence residual {:e}, \
                         true residual {residual:e}, imbalance {}",
                        recurrence / b_norm,
                        cpu::checked(balance)
                    );
                    if let Some((_, tolerance)) = balance {
                        imbalance_tolerance = tolerance;
                    }
                    let solver = "the perfusion's conjugate gradient on the GPU";
                    if convergence.step(solver, iterations, residual, balance)? {
                        break;
                    }
                    // Past the residual's convergence the imbalance's window ([`Convergence`])
                    // and MAX_ITERATIONS bound the solve.
                    if window_end && !convergence.residual_converged() {
                        if residual > STAGNATION_FACTOR * window_start {
                            let what = format!(
                                "stagnated at iteration {iterations}: the residual fell from \
                                 {window_start:e} by less than a factor {STAGNATION_FACTOR} \
                                 over {STAGNATION_WINDOW} iterations"
                            );
                            return Err(self.failure(what, b_norm, tolerances));
                        }
                        window_start = residual;
                    }
                } else {
                    log::debug!(
                        "perfusion on the GPU, iteration {iterations}: recurrence residual {:e}",
                        recurrence / b_norm
                    );
                }
                if iterations == MAX_ITERATIONS {
                    let what = format!("did not converge in {MAX_ITERATIONS} iterations");
                    return Err(self.failure(what, b_norm, tolerances));
                }
                self.precondition()?;
                let rz_next = self.dot(R, Z)?;
                self.update_direction(rz_next / rz)?;
                rz = rz_next;
            }
        }
        let solved = Instant::now();
        times.iterations = (solved - start).as_secs_f64();
        let finished = self.finish(iterations, residual, imbalance_tolerance)?;
        log::debug!(
            "perfusion on the GPU: {iterations} iterations in {:.3} s, the pressures and the \
             solution in {:.3} s",
            times.iterations,
            solved.elapsed().as_secs_f64()
        );
        Ok(finished)
    }

    /// The solution of the pressures of slot `X` after `iterations` iterations of the residual
    /// `residual` and the imbalance's tolerance `imbalance_tolerance`, and the voxels' pressures
    /// on the device (those of its [`PerfusionSolution::tissue_pa`]): slot `X` made the voxels'
    /// pressures in place (a held voxel's its boundary's, NaN where no unknown) and downloaded
    /// ([`download_staged`]), the terminals' flows summed on the device per well with the CPU's
    /// bits ([`cpu::terminal_flows`]), the other flows on the host ([`cpu::solution_of`]).
    fn finish(
        mut self,
        iterations: u32,
        residual: f64,
        imbalance_tolerance: f64,
    ) -> Result<(PerfusionSolution, Kept), VoxelError> {
        let (device, problem) = (self.device, self.problem);
        let voxels = problem.grid.len();
        let dims = problem.grid.dims;
        let [nx, ny, nz] = dims32(dims);
        // The held boundaries' pressures by tag less 1, held to the solution's download; one NaN
        // without held voxels, never read.
        let held_pa: Vec<f64> = match problem.held.is_empty() {
            true => vec![f64::NAN],
            false => problem.held.iter().map(|held| held.pressure_pa).collect(),
        };
        let held_pa = Buffer::from_host(device, &held_pa)?;
        let held_at = address(&held_pa, device);
        let (tx, _) = self.at(X);
        launch!(
            device,
            self.k.pressures,
            grid3(dims, false),
            &nx,
            &ny,
            &nz,
            &self.fine,
            &held_at,
            &tx
        )?;
        let mut terminal_flow = vec![0.0; problem.graph.terminals.len()];
        if let Some(wells) = &mut self.wells {
            wells.upload_nodes(device, problem, &self.n[X], false)?;
            wells.sums(device, (tx, false), TERMINAL)?;
            for (well, sum) in problem.wells.wells().iter().zip(&wells.host_sums) {
                terminal_flow[well.terminal as usize] += sum;
            }
        }
        // Zero bits are 0.0: every value is written by the download.
        let mut tissue_pa = Arc::<[f64]>::from(vec![0.0; 0]);
        if voxels > 0 {
            // SAFETY: zero bits are a valid f64, 0.0.
            tissue_pa = unsafe { Arc::<[f64]>::new_zeroed_slice(voxels).assume_init() };
            let into = Arc::get_mut(&mut tissue_pa).expect("a new Arc");
            download_staged(device, tx, into)?;
        }
        // Slot `X` is the first.
        const _: () = assert!(X == 0);
        let Gpu {
            x: pressure,
            faces,
            n: [node_pa, ..],
            held_faces,
            source,
            ..
        } = self;
        let kept = Kept { pressure, faces };
        let pressures = cpu::Pressures {
            tissue_pa,
            node_pa,
            terminal_flow,
        };
        let solution = cpu::solution_of(
            problem,
            &held_faces,
            source,
            pressures,
            iterations,
            residual,
            imbalance_tolerance,
        );
        Ok((solution, kept))
    }
}

/// A red-black half sweep of colour `colour` on `level` of coefficients `coeffs`.
fn half_sweep(
    device: &CudaDevice,
    k: &Kernels,
    coeffs: Coeffs,
    level: &Level,
    colour: u32,
) -> Result<(), VoxelError> {
    let [nx, ny, nz] = dims32(level.dims);
    let cfg = grid3(level.dims, true);
    launch_on!(
        device,
        coeffs,
        k.half_sweep,
        cfg,
        [&nx, &ny, &nz, &colour],
        [&level.b, &level.x]
    )
}

/// The V-cycle of the first of `levels`, level `l` of the multigrid, on its right-hand side from
/// its iterate, the coarser levels below it: the CPU's ([`crate::multigrid::Multigrid`]). `fine`
/// is the finest level of the operator and `coarse` holds the coefficients of the coarse levels;
/// a value of a level takes `size` bytes.
fn cycle(
    device: &CudaDevice,
    k: &Kernels,
    fine: &FineArg,
    coarse: &[CoarseCoeffs],
    levels: &[Level],
    l: usize,
    size: usize,
) -> Result<(), VoxelError> {
    let coeffs = if l == 0 {
        Coeffs::Fine(fine)
    } else {
        Coeffs::Coarse(&coarse[l - 1])
    };
    let (level, coarser) = levels.split_first().expect("a level");
    let [nx, ny, nz] = dims32(level.dims);
    let Some(next) = coarser.first() else {
        let half_sweeps = COARSEST_HALF_SWEEPS as u32;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (COARSEST_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        return launch_on!(
            device,
            coeffs,
            k.coarsest,
            cfg,
            [&nx, &ny, &nz, &half_sweeps],
            [&level.b, &level.x]
        );
    };
    for _ in 0..SMOOTHING_SWEEPS {
        half_sweep(device, k, coeffs, level, 0)?;
        half_sweep(device, k, coeffs, level, 1)?;
    }
    let [cx, cy, cz] = dims32(next.dims);
    launch_on!(
        device,
        coeffs,
        k.residual_restrict,
        grid3(next.dims, false),
        [&nx, &ny, &nz, &cx, &cy, &cz],
        [&level.b, &level.x, &next.b]
    )?;
    zero(device, next.x, next.cells() * size)?;
    cycle(device, k, fine, coarse, coarser, l + 1, size)?;
    let cfg = grid3(level.dims, false);
    match coeffs {
        Coeffs::Fine(op) => launch!(
            device,
            k.prolong.fine,
            cfg,
            &nx,
            &ny,
            &nz,
            &cx,
            &cy,
            op,
            &next.x,
            &level.x,
        )?,
        Coeffs::Coarse(c) => launch!(
            device,
            k.prolong.coarse,
            cfg,
            &nx,
            &ny,
            &nz,
            &cx,
            &cy,
            &c.diag,
            &next.x,
            &level.x,
        )?,
    }
    for _ in 0..SMOOTHING_SWEEPS {
        half_sweep(device, k, coeffs, level, 1)?;
        half_sweep(device, k, coeffs, level, 0)?;
    }
    Ok(())
}

/// The dot product of the vectors at the device addresses `a` (in double) and `b` (in double, or
/// in `REAL` for `brick_dot_real`) over the voxels of a grid of `dims` voxels on `device`: a
/// plain sum per brick of the grid (`kernels`: `brick_dot` or `brick_dot_real`) combined in the
/// fixed tree on the device (`dot_tree`), the scratch `partial` (a value per brick) and `out`.
///
/// Errors: [`VoxelError::Cuda`] where a launch or the copy fails.
fn grid_dot(
    device: &CudaDevice,
    kernels: [&CudaFunction; 2],
    dims: [usize; 3],
    [a, b]: [u64; 2],
    (partial, out): (&mut Buffer<f64>, &mut Buffer<f64>),
) -> Result<f64, VoxelError> {
    let [brick_dot, dot_tree] = kernels;
    let bricks = brick_count(dims);
    let [nx, ny, nz] = dims.map(|n| n as u64);
    launch!(
        device,
        *brick_dot,
        linear(LANES * bricks, BLOCK),
        &nx,
        &ny,
        &nz,
        &a,
        &b,
        &mut partial.slice
    )?;
    let tree = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (TREE_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let n = bricks as u64;
    launch!(
        device,
        *dot_tree,
        tree,
        &mut partial.slice,
        &n,
        &mut out.slice
    )?;
    let mut value = [0.0];
    (device.stream().memcpy_dtoh(&out.slice, &mut value))
        .map_err(|e| cuda_error("a dot product from the device", e))?;
    device.synchronize()?;
    Ok(value[0])
}

/// The dot product of `a` and `b`, a value per voxel of a grid of `dims` voxels, on `device` as
/// the solver's conjugate gradient takes it over the tissue ([`grid_dot`]), for the tests.
///
/// Errors: [`VoxelError::Cuda`] where NVRTC, an allocation, a launch or a copy fails.
pub(crate) fn tissue_dot(
    device: &CudaDevice,
    dims: [usize; 3],
    a: &[f64],
    b: &[f64],
) -> Result<f64, VoxelError> {
    let module = perfusion_module(device, Precision::Double)?;
    let kernels = [module.function("brick_dot")?, module.function("dot_tree")?];
    let (a, b) = (Buffer::from_host(device, a)?, Buffer::from_host(device, b)?);
    let mut partial = Buffer::zeros(device, brick_count(dims).max(1))?;
    let mut out = Buffer::zeros(device, 1)?;
    let scratch = (&mut partial, &mut out);
    let at = [address(&a, device), address(&b, device)];
    grid_dot(device, [&kernels[0], &kernels[1]], dims, at, scratch)
}

/// The tissue fraction of each voxel of the samples `lumen` in the lumen as the perfusion's
/// kernels decode it (`wells.cuh`'s `fraction`), downloaded from `device`.
///
/// Errors: [`VoxelError::Cuda`] where NVRTC, an allocation, a launch or a copy fails.
pub(crate) fn tissue_fractions(device: &CudaDevice, lumen: &[u8]) -> Result<Vec<f32>, VoxelError> {
    if lumen.is_empty() {
        return Ok(Vec::new());
    }
    let module = perfusion_module(device, Precision::Double)?;
    let kernel = module.function("tissue_fractions")?;
    let samples = Buffer::from_host(device, lumen)?;
    let mut out = Buffer::<f32>::zeros(device, lumen.len())?;
    let n = lumen.len() as u64;
    launch!(
        device,
        kernel,
        linear(lumen.len(), 256),
        &n,
        &samples.slice,
        &mut out.slice
    )?;
    let mut fractions = vec![0.0f32; lumen.len()];
    (device.stream().memcpy_dtoh(&out.slice, &mut fractions))
        .map_err(|e| cuda_error("the tissue fractions from the device", e))?;
    device.synchronize()?;
    Ok(fractions)
}

/// The terms of the wells' sums on the device (`ball_sums`'s modes), for the tests' readback of
/// their parts ([`crate::testing::ball_parts`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BallTerm {
    /// The flow into a node from the voxels, `g x_t` (the CPU's `well_sums`).
    Flow,
    /// The magnitude of a coupling, `g (|x_n| + |x_t|)` (the CPU's `well_magnitudes`).
    Magnitude,
    /// The flow out of a node into the voxels, `g (x_n - x_t)` (the CPU's `well_flows_out`).
    Terminal,
}

/// Each well's sum of the `term` over its links with the voxels at `x_t` and the nodes at `x_n`
/// on `device` in double (`ball_sums`), and the sum of each segment of its box's rows it is
/// combined from ([`crate::Well`]'s `segments` on; NaN for a segment without a link): the
/// segments' sums, then the wells'.
///
/// Errors: [`VoxelError::Cuda`] where NVRTC, an allocation, a launch or a copy fails (the
/// kernel is the module's of the solve, [`perfusion_module`]).
pub(crate) fn ball_parts(
    problem: &PerfusionProblem,
    device: &CudaDevice,
    (x_t, x_n): (&[f64], &[f64]),
    term: BallTerm,
) -> Result<(Vec<f64>, Vec<f64>), VoxelError> {
    let module = perfusion_module(device, Precision::Double)?;
    let Some(mut wells) = Wells::new(problem, device, &module, false)? else {
        return Ok((Vec::new(), Vec::new()));
    };
    let mode = match term {
        BallTerm::Flow => FLOW,
        BallTerm::Magnitude => MAGNITUDE,
        BallTerm::Terminal => TERMINAL,
    };
    wells.upload_nodes(device, problem, x_n, term == BallTerm::Magnitude)?;
    let x = Buffer::from_host(device, x_t)?;
    let first: Vec<u64> = problem.wells.wells().iter().map(|w| w.segments).collect();
    let first = Buffer::from_host(device, &first)?;
    let count = problem.wells.sizes().segments as usize;
    let mut segments = Buffer::from_host(device, &vec![f64::NAN; count.max(1)])?;
    let arg = wells.device.arg(device.stream());
    let cfg = linear(wells.host_sums.len() * 32, BALL_THREADS);
    launch!(
        device,
        wells.ball_parts,
        cfg,
        &arg,
        &wells.tissue.slice,
        &x.slice,
        &wells.node.slice,
        &mode,
        &first.slice,
        &mut segments.slice,
        &mut wells.sums.slice
    )?;
    let what = "the wells' sums and their segments' from the device";
    let mut parts = vec![0.0; count.max(1)];
    (device.stream().memcpy_dtoh(&segments.slice, &mut parts)).map_err(|e| cuda_error(what, e))?;
    parts.truncate(count);
    let mut sums = vec![0.0; wells.host_sums.len()];
    (device.stream().memcpy_dtoh(&wells.sums.slice, &mut sums)).map_err(|e| cuda_error(what, e))?;
    device.synchronize()?;
    Ok((parts, sums))
}

#[cfg(test)]
mod tests {
    use contracts::{Precision, VoxelWellLinks};

    use super::{WellSizes, takes_table};
    use crate::cuda::memory::{
        Diffusing, FieldNeed, PhaseNeed, ensure_run_fits, run_need, well_links_way,
    };
    use crate::transport::PlanSizes;

    /// Wells of `wells` balls and `links` links.
    fn sizes(wells: u64, links: u64) -> WellSizes {
        WellSizes {
            wells,
            links,
            ..WellSizes::default()
        }
    }

    /// The bytes of a solve walking the bins: below the table's, whose bytes only add.
    const WITHOUT: u64 = 10;

    #[test]
    fn the_table_is_taken_only_with_a_tenth_of_the_card_free_after() {
        // A card of 1000 bytes, 900 free: a solve of 800 leaves exactly a tenth.
        let (total, free) = (1000, 900);
        let with = sizes(3, 50);
        assert!(takes_table(&with, 800, WITHOUT, free, total));
        assert!(
            !takes_table(&with, 801, WITHOUT, free, total),
            "a byte into the headroom"
        );
        assert!(
            !takes_table(&with, 900, WITHOUT, free, total),
            "fits, but no headroom"
        );
        assert!(
            !takes_table(&with, 2000, WITHOUT, free, total),
            "does not fit"
        );
        // Set 1000 trees at 100 um on an RTX 4090: the card's total and the memory free at solve
        // time (its context taken) from a run's log on hu-gpu, 24836308992 bytes free of
        // 25250627584. In single the solve takes 61.8 bytes per voxel without the table and 20.7
        // more with it (6.7e8 links on 2e8 voxels): 1.65e10 bytes leave a third of the card.
        let (card, free) = (25_250_627_584, 24_836_308_992);
        let set_1000 = sizes(3003, 672_773_679);
        let without = 12_360_000_000;
        assert!(takes_table(&set_1000, 16_500_000_000, without, free, card));
        assert!(!takes_table(&set_1000, 22_940_745_728, without, free, card));
    }

    #[test]
    fn the_table_is_not_taken_where_there_are_no_links_or_its_wells_pass_24_bits() {
        let (total, free) = (1000, 1000);
        assert!(
            !takes_table(&sizes(3, 0), 10, WITHOUT, free, total),
            "no links"
        );
        let most = 1u64 << 24;
        assert!(takes_table(&sizes(most - 1, 50), 10, WITHOUT, free, total));
        assert!(
            !takes_table(&sizes(most, 50), 10, WITHOUT, free, total),
            "a well past 24 bits"
        );
        // The compact table's starts are 64-bit: links past 32 bits are read from it.
        let past = u64::from(u32::MAX) + 1;
        assert!(takes_table(&sizes(3, past), 10, WITHOUT, free, total));
    }

    /// The sizes of a plan of set 10000 trees at 100 um (`tests/device_plan.rs`), its wells'
    /// counts `wells`.
    fn plan(wells: WellSizes) -> PlanSizes {
        PlanSizes {
            voxels: 200_000_000,
            dims: [1000, 1000, 200],
            cells: 180_000_000,
            nodes: 300_000,
            faces: 540_000_000,
            edges: 300_000,
            well_links: wells.links,
            wells,
            boundary_faces: 3,
            boundaries: 3,
            source: true,
            held: 0,
            wall_faces: 0,
        }
    }

    #[test]
    fn the_run_and_the_solve_choose_the_well_links_by_one_rule() {
        // The run's early check (`ensure_run_fits`) and the perfusion's solve (`takes_table`)
        // both go through `well_links_way`: for the same needs with and without the table, on
        // every card from one that holds only the bins to one with room to spare, they choose
        // the same way. The plans: set 10000's (the table adds 4 bytes a link), and one of few
        // links but many entries in the bins, whose table takes less than the bins.
        let set_10000 = WellSizes {
            wells: 130_000,
            rows: 1_000_000_000,
            segments: 5_000_000_000,
            samples: 2_000_000_000,
            bins: 25_000_000,
            binned: 5_000_000_000,
            links: 6_700_000_000,
        };
        let few_links = WellSizes {
            links: 1_000,
            binned: 20_000_000_000,
            ..set_10000
        };
        let fields = [FieldNeed {
            id: "ged",
            diffusing: Diffusing::Jacobi,
        }];
        for wells in [set_10000, few_links] {
            let blood = PhaseNeed {
                sizes: plan(wells),
                solve: 1 << 30,
                fields: &fields,
            };
            let need = |table| run_need(&blood, None, None, None, Precision::Single, table).1;
            let (with, without) = (need(true), need(false));
            let least = with.min(without);
            let (mut tables, mut bins) = (0, 0);
            for step in 0..=60u64 {
                let total = least + step * (least / 20);
                let free = total;
                let run = ensure_run_fits(&blood, None, None, None, Precision::Single, free, total)
                    .unwrap();
                let rule = well_links_way(true, with, without, free, total);
                assert_eq!(run, rule, "{wells:?}: the run on {total} bytes");
                let solve = takes_table(&wells, with, without, free, total);
                assert_eq!(
                    solve,
                    rule == VoxelWellLinks::Table,
                    "{wells:?}: the solve on {total} bytes"
                );
                match rule {
                    VoxelWellLinks::Table => tables += 1,
                    VoxelWellLinks::Bins => bins += 1,
                }
            }
            if with <= without {
                assert_eq!(
                    bins, 0,
                    "{wells:?}: a table of no more bytes is always taken"
                );
            } else {
                assert!(tables > 0 && bins > 0, "{wells:?}: both ways met");
            }
        }
    }
}
