//! The implicit diffusion of a transport's field on a CUDA device ([`DeviceDiffusion`],
//! `kernels/diffusion.cu`), after the sweep of each step ([`super::gpu::Sweep`]): the CPU's
//! ([`super::Diffusion`]) operation for operation, its bits in double and those of its float path
//! (the emulated sweep's) in single, the same iterations.
//!
//! The solve's passes run in the order of the voxels, a warp per brick of [`crate::reduce`] or a
//! thread per voxel, each reading its voxel's and its neighbours' values side by side: the solve's
//! vectors are a value per voxel of the grid (the iterate, the residual, the search direction and,
//! under the V-cycle, the preconditioned residual), the iterate in the sweep's buffer of the values
//! at the step's start, which the sweep is done with and which holds a value per voxel where its
//! field diffuses ([`crate::cuda::memory::transport_buffers`]). The passes between the slots and
//! the voxels run in the order of the slots where they read or write the slots' values: the first
//! takes each tissue cell's value after the sweep from its slot to its voxel; the solution's fluxes
//! are summed per voxel, then applied a thread per slot. Under Jacobi a step's first pass gives the
//! true residual, the search direction and the four sums of the first iteration at once (the case
//! of the vessel sets, which converge in one iteration or two). The finest level stores no
//! coefficient: per voxel a byte of its samples in the lumen gives its faces' conductances and its
//! storage over the step from two tables, and its held links' conductances come from its bead
//! links; the V-cycle's coarse levels hold theirs, built on the device from the finest level (in
//! single from the levels as float holds them) when the step changes. Each iteration's dot products
//! are sums per brick of the grid combined in the fixed tree ([`crate::reduce`]), read by the host,
//! which runs the conjugate gradient's scalars in double as the CPU does. The solution is applied
//! on the device: in double each cell's amount less its fluxes over its storage, in single each
//! flux rounded once to the field's fixed point and taken from the cell's amount, so the balance
//! stays exact; the held links' amounts are booked into their faces' totals.

use std::sync::atomic::{AtomicU8, Ordering};

use cudarc::driver::{CudaFunction, DeviceRepr, LaunchConfig, PushKernelArg};

use super::device_plan::{address, download};
use super::diffusion::{
    DIFFUSION_MAX_ITERATIONS, DIFFUSION_RESIDUAL_FLOOR, DIFFUSION_RTOL_DOUBLE,
    DIFFUSION_RTOL_SINGLE, DiffusionTally, KAPPA_VCYCLE, Preconditioner,
};
use super::gpu::ArraysArg;
use super::plan::TissueCoefficients;
use crate::VoxelError;
use crate::cuda::memory::{Buffer, transport_part, vcycle_bytes};
use crate::cuda::{COARSEST_THREADS, CudaDevice, Module, Real, cuda_error, grid3, linear};
use crate::fractions::{SAMPLES, tissue_of};
use crate::multigrid::{COARSEST_HALF_SWEEPS, SMOOTHING_SWEEPS, level_dims};
use crate::reduce::{LANES, Neumaier, brick_count};

/// The amounts the held links moved per boundary face since time 0: what entered, what left.
type HeldTotals = (Vec<Neumaier>, Vec<Neumaier>);

/// The preconditioner the diffusions made now take at every step, for the measures of its cost
/// ([`crate::testing::force_device_preconditioner`]): 0 the one their diffusion number chooses
/// ([`KAPPA_VCYCLE`]), 1 Jacobi, 2 the V-cycle.
pub(crate) static FORCED: AtomicU8 = AtomicU8::new(0);

/// The preconditioner at the diffusion number `kappa`: the one [`FORCED`], else the V-cycle above
/// [`KAPPA_VCYCLE`].
fn takes_vcycle(kappa: f64) -> bool {
    match FORCED.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => kappa > KAPPA_VCYCLE,
    }
}

/// The threads of a block of the diffusion's kernels over the bricks, the voxels and the boundary
/// faces (`sweep.cu`'s `SWEEP_THREADS`).
const THREADS: u32 = 256;

/// The bricks of a block of the kernels with a warp per brick.
const BRICKS_PER_BLOCK: usize = THREADS as usize / LANES;

/// The blocks of `dif_fluxes` and `dif_apply` on a grid of `bricks` bricks, a warp per brick: the
/// cells floored and the amounts the floor added `dif_apply` leaves per block
/// ([`crate::cuda::memory::diffusion_buffers`]).
pub(crate) fn apply_blocks(bricks: usize) -> usize {
    bricks.div_ceil(BRICKS_PER_BLOCK).max(1)
}

/// The threads of the block of `dif_tree` and `dif_floored` (`diffusion.cu`'s
/// `DIF_TREE_THREADS`).
const TREE_THREADS: u32 = 1024;

/// Launches the kernel `$f` on `$stream` with `$cfg` and the arguments `$arg`.
macro_rules! launch {
    ($stream:expr, $f:expr, $cfg:expr, $($arg:expr),+ $(,)?) => {{
        let mut builder = $stream.launch_builder(&$f);
        $(builder.arg($arg);)+
        // SAFETY: the arguments match the kernel's parameters in number, type and order (the
        // structs [`ArraysArg`], [`DifArg`] and [`DifFineArg`] those of the kernels, field for
        // field, their sizes asserted on both sides), and its buffers hold every value it reads
        // and writes: the grid's and the levels' dims are those of the buffers allocated for
        // them, the slots and faces those of the sweep's flows, alive while it is.
        unsafe { builder.launch($cfg) }
            .map(|_| ())
            .map_err(|e| cuda_error(concat!("the kernel ", stringify!($f)), e))
    }};
}

/// The arrays of the diffusion and its grid as the kernels take them: `diffusion.cu`'s `Dif`,
/// field for field, every field 8 bytes (the fields' docs on [`DeviceDiffusion`]'s buffers of
/// the same names); an address of 0 for a buffer it has none of.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct DifArg {
    nx: u64,
    ny: u64,
    nz: u64,
    bricks: u64,
    samples: u64,
    face: u64,
    volume: u64,
    r: u64,
    p: u64,
    z: u64,
    partial: u64,
}

// The kernels' `Dif` holds 11 fields of 8 bytes.
const _: () = assert!(std::mem::size_of::<DifArg>() == 11 * 8);

// SAFETY: plain old data of the kernels' `Dif`, field for field.
unsafe impl DeviceRepr for DifArg {}

/// The V-cycle's finest level as the kernels take it: `diffusion.cu`'s `DifFine`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct DifFineArg {
    a: ArraysArg,
    d: DifArg,
}

// SAFETY: plain old data of the kernels' `DifFine`, field for field.
unsafe impl DeviceRepr for DifFineArg {}

/// The diffusion's kernels, of the sweep's module.
#[derive(Debug)]
struct Kernels {
    samples: CudaFunction,
    tree: CudaFunction,
    gather: CudaFunction,
    fluxes: CudaFunction,
    start: CudaFunction,
    true_residual: CudaFunction,
    seed: CudaFunction,
    pq: CudaFunction,
    update: CudaFunction,
    direction: CudaFunction,
    apply: CudaFunction,
    floored: CudaFunction,
    book: CudaFunction,
    fine_half_sweep: CudaFunction,
    fine_residual_restrict: CudaFunction,
    fine_prolong: CudaFunction,
    fine_coarsest: CudaFunction,
    fine_coarsen: CudaFunction,
    half_sweep: CudaFunction,
    residual_restrict: CudaFunction,
    prolong: CudaFunction,
    coarsest: CudaFunction,
    coarsen: CudaFunction,
    coarse_diag: CudaFunction,
}

impl Kernels {
    /// The kernels of `module`, the sweep's.
    ///
    /// Errors: [`VoxelError::Cuda`] where a kernel is missing.
    fn of(module: &Module) -> Result<Kernels, VoxelError> {
        Ok(Kernels {
            samples: module.function("dif_samples")?,
            tree: module.function("dif_tree")?,
            gather: module.function("dif_gather")?,
            fluxes: module.function("dif_fluxes")?,
            start: module.function("dif_start")?,
            true_residual: module.function("dif_true")?,
            seed: module.function("dif_seed")?,
            pq: module.function("dif_pq")?,
            update: module.function("dif_update")?,
            direction: module.function("dif_direction")?,
            apply: module.function("dif_apply")?,
            floored: module.function("dif_floored")?,
            book: module.function("dif_book")?,
            fine_half_sweep: module.function("dif_half_sweep")?,
            fine_residual_restrict: module.function("dif_residual_restrict")?,
            fine_prolong: module.function("dif_prolong")?,
            fine_coarsest: module.function("dif_coarsest")?,
            fine_coarsen: module.function("dif_coarsen")?,
            half_sweep: module.function("half_sweep")?,
            residual_restrict: module.function("residual_restrict")?,
            prolong: module.function("prolong")?,
            coarsest: module.function("coarsest")?,
            coarsen: module.function("coarsen")?,
            coarse_diag: module.function("coarse_diag")?,
        })
    }
}

/// A coarse level of the V-cycle: its cells along each axis, its diagonal and faces towards `+x`,
/// `+y`, `+z`, its iterate and its right-hand side (its held faces and its storages over the step
/// while the levels are built).
struct CoarseLevel<R: Real> {
    dims: [usize; 3],
    diag: Buffer<R>,
    face: [Buffer<R>; 3],
    x: Buffer<R>,
    b: Buffer<R>,
}

/// The V-cycle's buffers: the preconditioned residual per voxel and the coarse levels.
struct VCycle<R: Real> {
    z: Buffer<R>,
    levels: Vec<CoarseLevel<R>>,
}

/// The implicit diffusion of a transport's field on a CUDA device, at its step.
pub(crate) struct DeviceDiffusion<R: Real> {
    /// The device.
    device: CudaDevice,
    /// The kernels.
    k: Kernels,
    /// The id of the field.
    field: String,
    /// The grid's voxels along x, y and z.
    dims: [usize; 3],
    /// The bricks of the grid.
    bricks: usize,
    /// The field's tissue coefficients.
    coefficients: TissueCoefficients,
    /// The greatest diffusion rate `sum D / S` of the tissue cells in 1/s.
    rate: f64,
    /// The step the coefficients are of in s, NaN before the first.
    dt: f64,
    /// The diffusion number of the step, `dt rate`.
    kappa: f64,
    /// The tolerance of the solve.
    rtol: f64,
    /// Whether the step takes the V-cycle.
    vcycle: bool,
    /// Per voxel its samples in the lumen, with a bit for a cell with held links, or none
    /// (`diffusion.cu`'s `Dif::samples`).
    samples: Buffer<u8>,
    /// Per pair of samples (lower, upper) the conductance of a face between tissue cells.
    face: Buffer<R>,
    /// Per samples a tissue cell's storage over the step, `S / h`.
    volume: Buffer<R>,
    /// Per voxel the residual, then per voxel the search direction: one buffer, which the apply's
    /// first pass takes as its scratch of 8 bytes a voxel (`dif_fluxes`).
    rp: Buffer<R>,
    /// Per sum and brick the bricks' sums of a pass.
    partial: Buffer<f64>,
    /// The sums of a pass.
    out: Buffer<f64>,
    /// In double per boundary face the amount that entered through it as a held link since time
    /// 0, a compensated sum (two doubles); one value in single, whose amounts join the sweep's.
    held_in: Buffer<f64>,
    /// ... that left, alike.
    held_out: Buffer<f64>,
    /// The blocks of `dif_apply`, a warp per brick ([`apply_blocks`]).
    apply_blocks: usize,
    /// Per block of `dif_apply` the cells floored in its step.
    floored: Buffer<u64>,
    /// Per block of `dif_apply` in double the amount the floor added in its step; a value in
    /// single, whose floor keeps the amounts.
    floor_added: Buffer<f64>,
    /// The cells floored and the bits of the amount the floor added since time 0.
    floored_total: Buffer<u64>,
    /// The V-cycle's buffers, from the first step that takes it.
    cycle: Option<VCycle<R>>,
    /// The diffusion number at the transport's step.
    kappa_at_dt: f64,
    /// The preconditioner at the transport's step.
    preconditioner_at_dt: Preconditioner,
    /// The steps diffused.
    steps: u64,
    /// The iterations of the steps.
    iterations: u64,
    /// The most iterations of a step.
    max_iterations: u32,
    /// The conjugate gradient's restarts over the steps.
    restarts: u64,
    /// Whether the solve in double restarts once a step at its first convergence, as the CPU's
    /// ([`crate::testing::restart_the_diffusion_once_a_step`]).
    pub(crate) restart_once: bool,
}

/// The cells along each axis of a level as the kernels' 32-bit arguments.
fn dims32(dims: [usize; 3]) -> [u32; 3] {
    dims.map(|n| n as u32)
}

/// `bytes` bytes at the device address `at` set to 0 on `device`'s stream.
fn zero(device: &CudaDevice, at: u64, bytes: usize) -> Result<(), VoxelError> {
    // SAFETY: the address and the bytes are those of a buffer the diffusion holds.
    unsafe { cudarc::driver::result::memset_d8_async(at, 0, bytes, device.stream().cu_stream()) }
        .map_err(|e| cuda_error("memset", e))
}

impl<R: Real> DeviceDiffusion<R> {
    /// The diffusion of the field `field` of the tissue coefficients `coefficients` on a
    /// transport's sweep of the arrays `arrays` (its flows of `bound_n` boundary faces on a grid
    /// of `dims` voxels), its greatest diffusion rate `rate` (1/s) found
    /// by the sweep, at the step `dt` s; its buffers in the order of
    /// [`crate::cuda::memory::diffusion_buffers`], the V-cycle's after them where the step takes
    /// it. `None` where nothing diffuses (a rate of 0), the CPU's [`super::Diffusion::new`].
    ///
    /// Errors: [`VoxelError::Memory`] where the V-cycle's buffers do not fit;
    /// [`VoxelError::Cuda`] where a kernel is missing, an allocation, a launch or a copy fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &CudaDevice,
        module: &Module,
        arrays: &ArraysArg,
        field: &str,
        coefficients: TissueCoefficients,
        rate: f64,
        dt: f64,
        (bound_n, dims): (usize, [usize; 3]),
    ) -> Result<Option<DeviceDiffusion<R>>, VoxelError> {
        if rate.is_nan() || rate <= 0.0 {
            return Ok(None);
        }
        let single = R::PRECISION == contracts::Precision::Single;
        let voxels: usize = dims.iter().product();
        let bricks = brick_count(dims);
        let held = if single { 1 } else { 2 * bound_n };
        let blocks = apply_blocks(bricks);
        let mut diffusion = DeviceDiffusion {
            device: device.clone(),
            k: Kernels::of(module)?,
            field: field.to_string(),
            dims,
            bricks,
            coefficients,
            rate,
            dt: f64::NAN,
            kappa: f64::NAN,
            rtol: if single {
                DIFFUSION_RTOL_SINGLE
            } else {
                DIFFUSION_RTOL_DOUBLE
            },
            vcycle: false,
            samples: Buffer::zeros(device, voxels)?,
            face: Buffer::from_host(device, &face_table::<R>(&coefficients))?,
            volume: Buffer::zeros(device, SAMPLES)?,
            rp: Buffer::zeros(device, 2 * voxels)?,
            partial: Buffer::zeros(device, 4 * bricks)?,
            out: Buffer::zeros(device, 4)?,
            held_in: Buffer::zeros(device, held)?,
            held_out: Buffer::zeros(device, held)?,
            apply_blocks: blocks,
            floored: Buffer::zeros(device, blocks)?,
            floor_added: Buffer::zeros(device, if single { 1 } else { blocks })?,
            floored_total: Buffer::zeros(device, 2)?,
            cycle: None,
            kappa_at_dt: dt * rate,
            preconditioner_at_dt: Preconditioner::Jacobi,
            steps: 0,
            iterations: 0,
            max_iterations: 0,
            restarts: 0,
            restart_once: false,
        };
        let stream = device.stream();
        let n = voxels as u64;
        let samples = address(&diffusion.samples, stream);
        launch!(
            stream,
            diffusion.k.samples,
            linear(voxels, THREADS),
            arrays,
            &n,
            &samples
        )?;
        diffusion.set_step(arrays, dt)?;
        diffusion.preconditioner_at_dt = diffusion.preconditioner();
        Ok(Some(diffusion))
    }

    /// The preconditioner of the step.
    fn preconditioner(&self) -> Preconditioner {
        match self.vcycle {
            true => Preconditioner::VCycle,
            false => Preconditioner::Jacobi,
        }
    }

    /// The arrays as the kernels take them.
    fn arg(&self) -> DifArg {
        let stream = self.device.stream();
        let [nx, ny, nz] = self.dims.map(|n| n as u64);
        DifArg {
            nx,
            ny,
            nz,
            bricks: self.bricks as u64,
            samples: address(&self.samples, stream),
            face: address(&self.face, stream),
            volume: address(&self.volume, stream),
            r: address(&self.rp, stream),
            p: address(&self.rp, stream)
                + (self.dims.iter().product::<usize>() * size_of::<R>()) as u64,
            z: self.cycle.as_ref().map_or(0, |c| address(&c.z, stream)),
            partial: address(&self.partial, stream),
        }
    }

    /// Takes the diffusion to the step `h` s: the storages over the step, the diffusion number and
    /// the preconditioner it chooses ([`KAPPA_VCYCLE`]), with the V-cycle's coarse levels built
    /// anew where it takes them (their buffers allocated at the first step that does). Nothing
    /// where `h` is the step already. The CPU's [`super::Diffusion::set_step`].
    ///
    /// Errors: [`VoxelError::Memory`] where the V-cycle's buffers do not fit;
    /// [`VoxelError::Cuda`] where an allocation, a launch or a copy fails.
    fn set_step(&mut self, arrays: &ArraysArg, h: f64) -> Result<(), VoxelError> {
        if h.to_bits() == self.dt.to_bits() {
            return Ok(());
        }
        let kappa = h * self.rate;
        self.vcycle = takes_vcycle(kappa);
        let volume: Vec<R> = (0..SAMPLES as u8)
            .map(|m| R::from_f64(self.coefficients.storage(tissue_of(m)) / h))
            .collect();
        let stream = self.device.stream();
        (stream.memcpy_htod(&volume, &mut self.volume.slice))
            .map_err(|e| cuda_error("the storages over the step to the device", e))?;
        (self.dt, self.kappa) = (h, kappa);
        if self.vcycle {
            self.build_levels(arrays)?;
        }
        Ok(())
    }

    /// The V-cycle's coarse levels at the step: each from the level before it (the first from
    /// the finest level, the solve's operator), its faces, held faces and storages summed in
    /// double and rounded to REAL once, then its diagonal; the buffers allocated at the first
    /// call. The CPU's [`crate::multigrid::Multigrid`] of the step.
    ///
    /// Errors: those of [`DeviceDiffusion::set_step`].
    fn build_levels(&mut self, arrays: &ArraysArg) -> Result<(), VoxelError> {
        if self.cycle.is_none() {
            let device = &self.device;
            let need = vcycle_bytes(self.dims, R::PRECISION);
            device.ensure_fits(&transport_part(&self.field), need)?;
            let voxels: usize = self.dims.iter().product();
            let z = Buffer::zeros(device, voxels)?;
            let levels = (level_dims(self.dims).into_iter().skip(1))
                .map(|dims| {
                    let n = dims.iter().product();
                    Ok(CoarseLevel {
                        dims,
                        diag: Buffer::zeros(device, n)?,
                        face: [
                            Buffer::zeros(device, n)?,
                            Buffer::zeros(device, n)?,
                            Buffer::zeros(device, n)?,
                        ],
                        x: Buffer::zeros(device, n)?,
                        b: Buffer::zeros(device, n)?,
                    })
                })
                .collect::<Result<Vec<_>, VoxelError>>()?;
            self.cycle = Some(VCycle { z, levels });
        }
        let stream = self.device.stream();
        let fine = DifFineArg {
            a: *arrays,
            d: self.arg(),
        };
        let cycle = self.cycle.as_ref().expect("the V-cycle's buffers");
        let size = std::mem::size_of::<R>();
        for l in 0..cycle.levels.len() {
            // The held voxels are cells of the finest level, beside the free voxels; on the
            // coarser levels the held faces lie inside the cells and scale as the faces.
            let held_scale: f64 = if l == 0 { 1.0 } else { 0.5 };
            let level = &cycle.levels[l];
            let [cx, cy, cz] = dims32(level.dims);
            let cfg = grid3(level.dims, false);
            let [c0, c1, c2] = level.face.each_ref().map(|f| address(f, stream));
            let (x, b) = (address(&level.x, stream), address(&level.b, stream));
            if l == 0 {
                launch!(
                    stream,
                    self.k.fine_coarsen,
                    cfg,
                    &cx,
                    &cy,
                    &cz,
                    &held_scale,
                    &fine,
                    &c0,
                    &c1,
                    &c2,
                    &x,
                    &b
                )?;
            } else {
                let finer = &cycle.levels[l - 1];
                let [fx, fy, fz] = dims32(finer.dims);
                let [f0, f1, f2] = finer.face.each_ref().map(|f| address(f, stream));
                let (held, well) = (address(&finer.x, stream), address(&finer.b, stream));
                launch!(
                    stream,
                    self.k.coarsen,
                    cfg,
                    &fx,
                    &fy,
                    &fz,
                    &cx,
                    &cy,
                    &cz,
                    &held_scale,
                    &f0,
                    &f1,
                    &f2,
                    &held,
                    &well,
                    &c0,
                    &c1,
                    &c2,
                    &x,
                    &b
                )?;
            }
            let diag = address(&level.diag, stream);
            launch!(
                stream,
                self.k.coarse_diag,
                cfg,
                &cx,
                &cy,
                &cz,
                &c0,
                &c1,
                &c2,
                &x,
                &b,
                &diag
            )?;
        }
        for level in &cycle.levels {
            let n: usize = level.dims.iter().product();
            zero(&self.device, address(&level.x, stream), n * size)?;
            zero(&self.device, address(&level.b, stream), n * size)?;
        }
        Ok(())
    }

    /// One pass of the brick kernel `launch` (given its launch's shape) whose `N` sums it leaves
    /// per brick, combined in the fixed tree and read back.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch or the copy fails.
    fn sums<const N: usize>(
        &self,
        launch: impl FnOnce(LaunchConfig) -> Result<(), VoxelError>,
    ) -> Result<[f64; N], VoxelError> {
        launch(linear(LANES * self.bricks, THREADS))?;
        let stream = self.device.stream();
        let (partial, out) = (address(&self.partial, stream), address(&self.out, stream));
        let (bricks, n) = (self.bricks as u64, N as u32);
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (TREE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        launch!(stream, self.k.tree, cfg, &partial, &bricks, &n, &out)?;
        let sums = download(&self.device, &self.out, 0..N, "the diffusion's sums")?;
        Ok(std::array::from_fn(|i| sums[i]))
    }

    /// The first pass of a step under Jacobi from the first iterate: the true residual, the search
    /// direction `p = z = r / diag`, and `[b . b, r . r, r . z, p . A p]`.
    fn start(&self, arrays: &ArraysArg) -> Result<[f64; 4], VoxelError> {
        let d = self.arg();
        let stream = self.device.stream();
        self.sums(|cfg| launch!(stream, self.k.start, cfg, arrays, &d))
    }

    /// The true residual `r = b - A x` of the iterate (`first`: the first iterate), and
    /// `[b . b, r . r, r . z]`: with `seed` (under Jacobi) `z = r / diag` the search direction `p`,
    /// else `r . z` 0.
    fn true_residual(
        &self,
        arrays: &ArraysArg,
        first: bool,
        seed: bool,
    ) -> Result<[f64; 3], VoxelError> {
        let d = self.arg();
        let stream = self.device.stream();
        let (first, seed) = (u32::from(first), u32::from(seed));
        self.sums(|cfg| launch!(stream, self.k.true_residual, cfg, arrays, &d, &first, &seed))
    }

    /// The V-cycle's preconditioned residual `z` (one V-cycle on `r` from zero), with `seed` the
    /// search direction `p = z`; returns `r . z`.
    fn precondition(&self, arrays: &ArraysArg, seed: bool) -> Result<f64, VoxelError> {
        self.cycle_on_r(arrays)?;
        let d = self.arg();
        let stream = self.device.stream();
        let seed = u32::from(seed);
        let [rz] = self.sums(|cfg| launch!(stream, self.k.seed, cfg, arrays, &d, &seed))?;
        Ok(rz)
    }

    /// One V-cycle on `A z = r` from `z = 0`.
    fn cycle_on_r(&self, arrays: &ArraysArg) -> Result<(), VoxelError> {
        let cycle = self
            .cycle
            .as_ref()
            .expect("the V-cycle's buffers at a step that takes it");
        let stream = self.device.stream();
        let voxels: usize = self.dims.iter().product();
        let z = address(&cycle.z, stream);
        zero(&self.device, z, voxels * std::mem::size_of::<R>())?;
        let fine = DifFineArg {
            a: *arrays,
            d: self.arg(),
        };
        self.cycle(&fine, address(&self.rp, stream), z, 0)
    }

    /// The V-cycle of level `l` (0 the finest, of `fine`; then the coarse levels) on its
    /// right-hand side at `b` from its iterate at `x`, the coarser levels below it: the CPU's
    /// ([`crate::multigrid::Multigrid`]).
    fn cycle(&self, fine: &DifFineArg, b: u64, x: u64, l: usize) -> Result<(), VoxelError> {
        let stream = self.device.stream();
        let cycle = self.cycle.as_ref().expect("the V-cycle's buffers");
        let dims = if l == 0 {
            self.dims
        } else {
            cycle.levels[l - 1].dims
        };
        let [nx, ny, nz] = dims32(dims);
        let coarse = (l > 0).then(|| {
            let level = &cycle.levels[l - 1];
            let [f0, f1, f2] = level.face.each_ref().map(|f| address(f, stream));
            (address(&level.diag, stream), f0, f1, f2)
        });
        let half_sweep = |colour: u32| -> Result<(), VoxelError> {
            let cfg = grid3(dims, true);
            match coarse {
                None => launch!(
                    stream,
                    self.k.fine_half_sweep,
                    cfg,
                    &nx,
                    &ny,
                    &nz,
                    &colour,
                    fine,
                    &b,
                    &x
                ),
                Some((diag, f0, f1, f2)) => launch!(
                    stream,
                    self.k.half_sweep,
                    cfg,
                    &nx,
                    &ny,
                    &nz,
                    &colour,
                    &diag,
                    &f0,
                    &f1,
                    &f2,
                    &b,
                    &x
                ),
            }
        };
        let Some(next) = cycle.levels.get(l) else {
            let half_sweeps = COARSEST_HALF_SWEEPS as u32;
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (COARSEST_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            return match coarse {
                None => launch!(
                    stream,
                    self.k.fine_coarsest,
                    cfg,
                    &nx,
                    &ny,
                    &nz,
                    &half_sweeps,
                    fine,
                    &b,
                    &x
                ),
                Some((diag, f0, f1, f2)) => launch!(
                    stream,
                    self.k.coarsest,
                    cfg,
                    &nx,
                    &ny,
                    &nz,
                    &half_sweeps,
                    &diag,
                    &f0,
                    &f1,
                    &f2,
                    &b,
                    &x
                ),
            };
        };
        for _ in 0..SMOOTHING_SWEEPS {
            half_sweep(0)?;
            half_sweep(1)?;
        }
        let [cx, cy, cz] = dims32(next.dims);
        let (next_b, next_x) = (address(&next.b, stream), address(&next.x, stream));
        let cfg = grid3(next.dims, false);
        match coarse {
            None => launch!(
                stream,
                self.k.fine_residual_restrict,
                cfg,
                &nx,
                &ny,
                &nz,
                &cx,
                &cy,
                &cz,
                fine,
                &b,
                &x,
                &next_b
            )?,
            Some((diag, f0, f1, f2)) => launch!(
                stream,
                self.k.residual_restrict,
                cfg,
                &nx,
                &ny,
                &nz,
                &cx,
                &cy,
                &cz,
                &diag,
                &f0,
                &f1,
                &f2,
                &b,
                &x,
                &next_b
            )?,
        }
        let n: usize = next.dims.iter().product();
        zero(&self.device, next_x, n * std::mem::size_of::<R>())?;
        self.cycle(fine, next_b, next_x, l + 1)?;
        let cfg = grid3(dims, false);
        match coarse {
            None => launch!(
                stream,
                self.k.fine_prolong,
                cfg,
                &nx,
                &ny,
                &nz,
                &cx,
                &cy,
                fine,
                &next_x,
                &x
            )?,
            Some((diag, ..)) => launch!(
                stream,
                self.k.prolong,
                cfg,
                &nx,
                &ny,
                &nz,
                &cx,
                &cy,
                &diag,
                &next_x,
                &x
            )?,
        }
        for _ in 0..SMOOTHING_SWEEPS {
            half_sweep(1)?;
            half_sweep(0)?;
        }
        Ok(())
    }

    /// One step `h` s after the sweep of the arrays `arrays`, whose step's buffer holds the iterate
    /// at its first address (the values at the step's start, which the sweep is done with, a value
    /// per voxel) and the values after the sweep at its second (the slots' values now). Solves the
    /// step's system from `x = u'` to the tolerance (the CPU's [`super::Diffusion::step`]: in
    /// double on the true residual, restarting where the recurrence's lied, in single on the
    /// recurrence's), then applies the solution to the values `u` (in single to the slots' amounts)
    /// and books the held links' amounts.
    ///
    /// Errors: [`VoxelError::Diffusion`] where the solve does not reach its tolerance;
    /// [`VoxelError::Memory`] and [`VoxelError::Cuda`] as [`DeviceDiffusion::set_step`].
    pub(crate) fn step(&mut self, arrays: &ArraysArg, h: f64) -> Result<(), VoxelError> {
        self.set_step(arrays, h)?;
        // The first iterate: the values after the sweep, each at its voxel (a thread per slot).
        let stream = self.device.stream();
        let cfg = linear((arrays.cells as usize).max(1), THREADS);
        launch!(stream, self.k.gather, cfg, arrays)?;
        let [iterations, restarts] = self.solve(arrays)?;
        self.apply(arrays)?;
        self.steps += 1;
        self.iterations += u64::from(iterations);
        self.restarts += u64::from(restarts);
        self.max_iterations = self.max_iterations.max(iterations);
        Ok(())
    }

    /// The conjugate gradient of the step from `x = u'`, the CPU's `Solver::solve` scalar for
    /// scalar. Returns its iterations and its restarts.
    ///
    /// Errors: [`VoxelError::Diffusion`] where it does not reach its tolerance;
    /// [`VoxelError::Cuda`] where a launch or a copy fails.
    fn solve(&self, arrays: &ArraysArg) -> Result<[u32; 2], VoxelError> {
        let single = R::PRECISION == contracts::Precision::Single;
        let rtol = match single {
            true => self.rtol,
            false => {
                let floor = DIFFUSION_RESIDUAL_FLOOR * f64::EPSILON * (1.0 + 2.0 * self.kappa);
                self.rtol.max(floor)
            }
        };
        let jacobi = !self.vcycle;
        // Under Jacobi the first pass gives the first iteration's `p . A p` too.
        let (b2, r2, mut rz, mut pq_known) = match jacobi {
            true => {
                let [b2, r2, rz, pq] = self.start(arrays)?;
                (b2, r2, rz, Some(pq))
            }
            false => {
                let [b2, r2, _] = self.true_residual(arrays, true, false)?;
                (b2, r2, f64::NAN, None)
            }
        };
        let b_norm = b2.sqrt();
        let tolerance = rtol * b_norm;
        let relative = |r: f64| if b_norm > 0.0 { r / b_norm } else { r };
        let mut r_norm = r2.sqrt();
        let (mut iterations, mut restarts) = (0, 0);
        if r_norm <= tolerance {
            return Ok([iterations, restarts]);
        }
        let failed = |iterations, r_norm| VoxelError::Diffusion {
            field: self.field.clone(),
            time: f64::NAN,
            kappa: self.kappa,
            iterations,
            residual: relative(r_norm),
        };
        let stream = self.device.stream();
        let d = self.arg();
        let jacobi_flag = u32::from(jacobi);
        if !jacobi {
            rz = self.precondition(arrays, true)?;
        }
        loop {
            if iterations == DIFFUSION_MAX_ITERATIONS {
                return Err(failed(iterations, r_norm));
            }
            iterations += 1;
            let pq = match pq_known.take() {
                Some(pq) => pq,
                None => self.sums::<1>(|cfg| launch!(stream, self.k.pq, cfg, arrays, &d))?[0],
            };
            if !(pq > 0.0 && rz.is_finite()) {
                return Err(failed(iterations, r_norm));
            }
            let alpha = rz / pq;
            let (a, na) = (R::from_f64(alpha), R::from_f64(-alpha));
            let [r2, rz_jacobi] = self.sums(|cfg| {
                launch!(
                    stream,
                    self.k.update,
                    cfg,
                    arrays,
                    &d,
                    &a,
                    &na,
                    &jacobi_flag
                )
            })?;
            r_norm = r2.sqrt();
            if r_norm <= tolerance {
                if single {
                    return Ok([iterations, restarts]);
                }
                // The recurrence's residual drifts from the true one: the true one decides, and
                // where it is not within the tolerance the conjugate gradient restarts from it
                // (under Jacobi its search direction made in the same pass).
                let [_, r2, rz_seed] = self.true_residual(arrays, false, jacobi)?;
                r_norm = r2.sqrt();
                if r_norm <= tolerance && !(self.restart_once && restarts == 0) {
                    return Ok([iterations, restarts]);
                }
                restarts += 1;
                rz = match jacobi {
                    true => rz_seed,
                    false => self.precondition(arrays, true)?,
                };
                continue;
            }
            let rz_next = match jacobi {
                true => rz_jacobi,
                false => self.precondition(arrays, false)?,
            };
            let beta = R::from_f64(rz_next / rz);
            rz = rz_next;
            let cfg = grid3(self.dims, false);
            launch!(
                stream,
                self.k.direction,
                cfg,
                arrays,
                &d,
                &beta,
                &jacobi_flag
            )?;
        }
    }

    /// The solution applied to the slots' values (in single to their amounts), the cells floored
    /// at 0 counted, and the held links' amounts booked.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch fails.
    fn apply(&self, arrays: &ArraysArg) -> Result<(), VoxelError> {
        let stream = self.device.stream();
        let d = self.arg();
        let (floored, added) = (
            address(&self.floored, stream),
            address(&self.floor_added, stream),
        );
        let blocks = self.apply_blocks as u32;
        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        launch!(stream, self.k.fluxes, cfg, arrays, &d)?;
        launch!(stream, self.k.apply, cfg, arrays, &d, &floored, &added)?;
        let total = address(&self.floored_total, stream);
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (TREE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        launch!(
            stream,
            self.k.floored,
            cfg,
            &floored,
            &added,
            &blocks,
            &total
        )?;
        let (held_in, held_out) = (
            address(&self.held_in, stream),
            address(&self.held_out, stream),
        );
        launch!(
            stream,
            self.k.book,
            linear(arrays.bound_n as usize, THREADS),
            arrays,
            &held_in,
            &held_out
        )?;
        Ok(())
    }

    /// The tally of the steps so far ([`super::Transport::diffusion`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    pub(crate) fn tally(&self) -> Result<DiffusionTally, VoxelError> {
        let floored = download(&self.device, &self.floored_total, 0..2, "the floor's tally")?;
        Ok(DiffusionTally {
            kappa: self.kappa_at_dt,
            preconditioner: self.preconditioner_at_dt,
            steps: self.steps,
            max_iterations: self.max_iterations,
            mean_iterations: if self.steps == 0 {
                0.0
            } else {
                self.iterations as f64 / self.steps as f64
            },
            restarts: self.restarts,
            floored: floored[0],
            floored_amount: f64::from_bits(floored[1]),
        })
    }

    /// In double the amounts the held links moved since time 0 per boundary face, what entered
    /// and what left, compensated sums; `None` in single, whose amounts join the sweep's faces'.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy fails.
    pub(crate) fn held_totals(&self, faces: usize) -> Result<Option<HeldTotals>, VoxelError> {
        if R::PRECISION == contracts::Precision::Single {
            return Ok(None);
        }
        let what = "the held links' amounts from the device";
        let pairs = |buffer: &Buffer<f64>| -> Result<Vec<Neumaier>, VoxelError> {
            let values = download(&self.device, buffer, 0..2 * faces, what)?;
            Ok((values.as_chunks::<2>().0.iter())
                .map(|&[sum, c]| Neumaier::from_parts(sum, c))
                .collect())
        };
        Ok(Some((pairs(&self.held_in)?, pairs(&self.held_out)?)))
    }
}

/// The conductance of a face between two tissue cells per pair of their samples in the lumen
/// `(lower, upper)`, `open hmean(t_lower, t_upper)` in double rounded to `R` once (the plan's,
/// [`TissueCoefficients::diffusive`]), a row of [`SAMPLES`] per lower samples.
fn face_table<R: Real>(coefficients: &TissueCoefficients) -> Vec<R> {
    let samples = 0..SAMPLES as u8;
    (samples.clone())
        .flat_map(|lower| {
            (samples.clone()).map(move |upper| {
                R::from_f64(coefficients.diffusive(tissue_of(lower), tissue_of(upper)))
            })
        })
        .collect()
}
