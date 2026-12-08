//! The perfusion solve on a CUDA device: the CPU's preconditioned conjugate gradient
//! ([`super::cpu`]), its tissue vectors on the device.
//!
//! The conjugate gradient runs in double: its vectors over the tissue are on the device, a value
//! per voxel of the grid, as are the operator's diagonal and faces; its vectors over the trees'
//! nodes are on the host, as is the exact tree solve. Each operator application and each
//! preconditioner application moves only a value per well between them: the voxels' well links
//! are built once on the device from the balls, in compressed rows where they fit ([`WellCsr`]),
//! else found from the balls at each use (`kernels/wells.cu`); the flows into a voxel from its
//! wells' nodes and each well's sum over its voxels have the CPU's bits. The imbalance's check
//! sums the magnitudes of the tissue's rows and of the wells' couplings on the device in the
//! CPU's order and downloads the two sums. The preconditioner's V-cycle runs in the precision's
//! `REAL` with the CPU's rules
//! (`kernels/multigrid.cu`): the finest level's smoother and residual read the operator's double
//! coefficients ([`Coeffs::Fine`]), held once on the device in either precision, the coarse
//! levels their own in `REAL` ([`Coeffs::Coarse`]). In single precision the outer conjugate
//! gradient, whose operator is that of the double precision problem, refines the V-cycle's
//! result to the double precision tolerance.
//!
//! Every reduction on the device has a fixed shape (`kernels/vector.cu`) and every other kernel
//! writes each value from the same reads, so the solve is the same bit for bit on every run of
//! the same build on the same device; the host's parts run as on the CPU.

use std::sync::Arc;
use std::time::Instant;

use contracts::Precision;
use cudarc::driver::{
    CudaFunction, CudaSlice, DevicePtr, DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits,
    result,
};
use rayon::prelude::*;

use super::balance::{self, BeadFaces};
use super::cpu::{
    self, Convergence, MAX_ITERATIONS, Nodes, Pair, STAGNATION_FACTOR, STAGNATION_WINDOW,
};
use super::multigrid::{COARSEST_HALF_SWEEPS, SMOOTHING_SWEEPS, level_dims};
use super::tree::TreeSolver;
use super::{BLOCK as SUM_BLOCK, PerfusionSolution, Tissue, Tolerances, VolumeSource};
use crate::cuda::download::download_staged;
use crate::cuda::memory::{Buffer, Released, device_perfusion_bytes, perfusion_bytes, solve_part};
use crate::cuda::scan::{SCAN, Scan, scan_items};
use crate::cuda::wells::{DeviceWells, WellCsr, wells_source};
use crate::cuda::{
    COARSEST_THREADS, CudaDevice, Module, REDUCE, Real, check_launch_dims, cuda_error, grid3,
    linear,
};
use crate::fractions::SAMPLES;
use crate::partition::{Slab, one_card_slab};
use crate::reduce::{LANES, brick_count};
use crate::{PerfusionProblem, VoxelError, WellSizes};

/// The source of the conjugate gradient's double precision vectors and operator.
const VECTOR: &str = include_str!("../../kernels/vector.cu");

/// The source of the multigrid, compiled per precision.
const MULTIGRID: &str = include_str!("../../kernels/multigrid.cu");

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
/// with the arguments `$pre`, then the coefficients (the diagonal and the three faces), then
/// `$post`.
macro_rules! launch_on {
    ($device:expr, $coeffs:expr, $variants:expr, $cfg:expr, [$($pre:expr),*], [$($post:expr),*]) => {
        match $coeffs {
            Coeffs::Fine(c) => launch!(
                $device, $variants.fine, $cfg, $($pre,)* &c.diag.slice, &c.face[0].slice,
                &c.face[1].slice, &c.face[2].slice, $($post),*
            ),
            Coeffs::Coarse(c) => launch!(
                $device, $variants.coarse, $cfg, $($pre,)* &c.diag.slice, &c.face[0].slice,
                &c.face[1].slice, &c.face[2].slice, $($post),*
            ),
        }
    };
}

/// The two variants of a multigrid kernel: for the finest level, whose coefficients are the
/// operator's in double, and for a coarse level, whose coefficients are `REAL`.
struct Variants {
    /// `<name>_fine`.
    fine: CudaFunction,
    /// `<name>`.
    coarse: CudaFunction,
}

/// The kernels of the solve.
struct Kernels {
    /// `vector.cu`: the operator.
    apply: CudaFunction,
    /// `y += a x`.
    axpy: CudaFunction,
    /// `y = x + b y`.
    xpby: CudaFunction,
    /// The dot product's sums per brick of the grid.
    brick_dot: CudaFunction,
    /// The dot product's bricks combined in the fixed tree.
    dot_tree: CudaFunction,
    /// The magnitudes of the tissue's rows of the residual, summed per block of voxels.
    magnitude_blocks: CudaFunction,
    /// A sum of values one after the other.
    sum_in_order: CudaFunction,
    /// The voxels' pressures from the unknowns'.
    pressures: CudaFunction,
    /// The values at the bead faces' voxels.
    gather: CudaFunction,
    /// The operator's faces closed between unknowns and others.
    mask_faces: CudaFunction,
    /// `multigrid.cu`: the faces, held faces and wells of a coarse level.
    coarsen: Variants,
    /// The diagonal of a coarse level.
    coarse_diag: CudaFunction,
    /// The finest level's right-hand side.
    load_b: CudaFunction,
    /// The finest level's iterate out.
    store_x: CudaFunction,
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
    /// The kernels on `device`, the multigrid's in `precision`.
    fn load(device: &CudaDevice, precision: Precision) -> Result<Kernels, VoxelError> {
        let vector = vector_module(device)?;
        let multigrid = device.module("multigrid", MULTIGRID, precision, &[])?;
        let variants = |name: &str| -> Result<Variants, VoxelError> {
            Ok(Variants {
                fine: multigrid.function(&format!("{name}_fine"))?,
                coarse: multigrid.function(name)?,
            })
        };
        Ok(Kernels {
            apply: vector.function("apply")?,
            axpy: vector.function("axpy")?,
            xpby: vector.function("xpby")?,
            brick_dot: vector.function("brick_dot")?,
            dot_tree: vector.function("dot_tree")?,
            magnitude_blocks: vector.function("magnitude_blocks")?,
            sum_in_order: vector.function("sum_in_order")?,
            pressures: vector.function("pressures")?,
            gather: vector.function("gather")?,
            mask_faces: vector.function("mask_faces")?,
            coarsen: variants("coarsen")?,
            coarse_diag: multigrid.function("coarse_diag")?,
            load_b: multigrid.function("load_b")?,
            store_x: multigrid.function("store_x")?,
            half_sweep: variants("half_sweep")?,
            residual_restrict: variants("residual_restrict")?,
            prolong: variants("prolong")?,
            coarsest: variants("coarsest")?,
        })
    }
}

/// The diagonal and the faces of the tissue block on a level, of the type `C`.
struct Coefficients<C> {
    /// The diagonal, 0 where the cell is no unknown.
    diag: Buffer<C>,
    /// The conductances to the neighbours along `+x`, `+y` and `+z`, 0 on the faces that do not
    /// join two unknowns.
    face: [Buffer<C>; 3],
}

impl<C: DeviceRepr + ValidAsZeroBits> Coefficients<C> {
    /// The coefficients of `n` cells, every value 0.
    fn zeros(device: &CudaDevice, n: usize) -> Result<Coefficients<C>, VoxelError> {
        Ok(Coefficients {
            diag: Buffer::zeros(device, n)?,
            face: [
                Buffer::zeros(device, n)?,
                Buffer::zeros(device, n)?,
                Buffer::zeros(device, n)?,
            ],
        })
    }
}

/// The coefficients of a level, as its kernels take them: the finest level's are the operator's,
/// in double, a coarse level's its own, in `REAL`.
enum Coeffs<'a, R> {
    /// The finest level's.
    Fine(&'a Coefficients<f64>),
    /// A coarse level's.
    Coarse(&'a Coefficients<R>),
}

impl<R> Clone for Coeffs<'_, R> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<R> Copy for Coeffs<'_, R> {}

/// The iterate and the right-hand side of a level of the multigrid on the device.
struct Level<R> {
    /// The cells along each axis.
    dims: [usize; 3],
    /// The iterate; the held faces' conductances while the coarse levels are built.
    x: Buffer<R>,
    /// The right-hand side; the wells' conductances while the coarse levels are built.
    b: Buffer<R>,
}

impl<R: Real> Level<R> {
    /// A level of `dims` cells, every value 0.
    fn zeros(device: &CudaDevice, dims: [usize; 3]) -> Result<Level<R>, VoxelError> {
        let n = dims.iter().product();
        Ok(Level {
            dims,
            x: Buffer::zeros(device, n)?,
            b: Buffer::zeros(device, n)?,
        })
    }
}

/// The dims of a level as the kernels' 32-bit arguments.
fn dims32(dims: [usize; 3]) -> [u32; 3] {
    dims.map(|n| n as u32)
}

/// The kernels' source of the wells' terms, compiled per precision with `--fmad=false` after
/// [`WELLS`].
const WELLS_KERNELS: &str = include_str!("../../kernels/wells.cu");

/// The sums of `ball_sums` (`kernels/wells.cu`): the flows `sum g x_t` into the nodes.
const FLOW: u32 = 0;
/// The magnitudes `sum g (|x_n| + |x_t|)` of the couplings.
const MAGNITUDE: u32 = 1;
/// The flows `sum g (x_n - x_t)` out of the nodes.
const TERMINAL: u32 = 2;

/// The bits of a voxel's link's entry below its well (`wells.cu`'s `INSIDE_BITS`).
const INSIDE_BITS: u32 = 8;
const _: () = assert!(SAMPLES < 1 << INSIDE_BITS);

/// The threads of a block of the wells' sums, a warp per ball: few, so the balls spread over the
/// device's multiprocessors.
const BALL_THREADS: u32 = 128;

/// The wells on the device ([`DeviceWells`]) with the voxels' tissue fractions their links'
/// conductances follow from, and a value per well to and from the host: the kernels of
/// `kernels/wells.cu` read the voxels' links from their compressed rows where the solve keeps
/// them, else find them from the balls; the balls' sums walk the balls.
struct Wells {
    /// The balls, their rows and bins.
    device: DeviceWells,
    /// The tissue fraction of each voxel.
    tissue: Buffer<f32>,
    /// The links of each voxel, where the solve stores them ([`fitting_wells`]).
    links: Option<WellCsr>,
    /// A value per well from the host: its node's.
    node: Buffer<f64>,
    /// A value per well to the host: its sum.
    sums: Buffer<f64>,
    /// The values of `node` on the host.
    host_node: Vec<f64>,
    /// The values of `sums` on the host.
    host_sums: Vec<f64>,
    /// The flows into the voxels from the nodes (`to_voxels`).
    to_voxels: CudaFunction,
    /// The sums over each ball (`ball_sums`).
    ball_sums: CudaFunction,
    /// The sums over each ball with their segments' sums, for the tests (`ball_parts`).
    ball_parts: CudaFunction,
}

impl Wells {
    /// The wells of `problem` on `device` with their kernels in `precision`, the voxels' links
    /// in compressed rows with `links`; `None` where it has none.
    fn new(
        problem: &PerfusionProblem,
        device: &CudaDevice,
        precision: Precision,
        links: bool,
    ) -> Result<Option<Wells>, VoxelError> {
        let Some(on_device) = DeviceWells::new(device, &problem.wells)? else {
            return Ok(None);
        };
        let source = format!("{REDUCE}\n{}\n{SCAN}\n{WELLS_KERNELS}", wells_source());
        let items = scan_items();
        let module = device.module("wells", &source, precision, &[items.as_str()])?;
        let n = problem.wells.len();
        let tissue = Buffer::from_host(device, &problem.fractions.tissue)?;
        let links = match links {
            true => Some(voxel_links(problem, device, &module, &on_device, &tissue)?),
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
            to_voxels: module.function("to_voxels")?,
            ball_sums: module.function("ball_sums")?,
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

    /// The flows into the voxels of a grid of `dims` voxels from the nodes uploaded
    /// ([`Wells::upload_nodes`]): taken from `y` (the device address of the operator's result),
    /// or with `load` the multigrid's right-hand side at the address `b` set to them plus `r`.
    fn to_voxels(
        &self,
        device: &CudaDevice,
        dims: [usize; 3],
        load: bool,
        [r, y, b]: [u64; 3],
    ) -> Result<(), VoxelError> {
        let [nx, ny, nz] = dims32(dims);
        let arg = self.device.arg(device.stream());
        let load = u32::from(load);
        let [start, entry] = match &self.links {
            Some(links) => [address(&links.start, device), address(&links.index, device)],
            None => [0, 0],
        };
        launch!(
            device,
            self.to_voxels,
            grid3(dims, false),
            &nx,
            &ny,
            &nz,
            &arg,
            &self.tissue.slice,
            &start,
            &entry,
            &self.node.slice,
            &load,
            &r,
            &y,
            &b
        )
    }

    /// Each well's sum of the `mode` over its links of the voxels' values at the device address
    /// `x` into `sums` on the device, in the shape of every ball sum
    /// ([`crate::wells::ball_sum`]), with the nodes' values
    /// uploaded ([`Wells::upload_nodes`]): the CPU's sums ([`cpu::well_sums`],
    /// [`cpu::well_magnitude`], [`cpu::terminal_flows`]).
    fn sums_on_device(&mut self, device: &CudaDevice, x: u64, mode: u32) -> Result<(), VoxelError> {
        let arg = self.device.arg(device.stream());
        let cfg = linear(self.host_sums.len() * 32, BALL_THREADS);
        launch!(
            device,
            self.ball_sums,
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
    fn sums(&mut self, device: &CudaDevice, x: u64, mode: u32) -> Result<(), VoxelError> {
        self.sums_on_device(device, x, mode)?;
        (device
            .stream()
            .memcpy_dtoh(&self.sums.slice, &mut self.host_sums))
        .map_err(|e| cuda_error("the wells' sums from the device", e))?;
        device.synchronize()
    }
}

/// The links of each voxel of `problem` with its wells (`wells` on `device`, the voxels' tissue
/// fractions `tissue`) in compressed rows, built by the kernels of `module`: each voxel's count,
/// their scan into the rows' starts, each voxel's links in the order of the wells.
///
/// Errors: [`VoxelError::Cuda`] where an allocation, a launch or a copy fails.
fn voxel_links(
    problem: &PerfusionProblem,
    device: &CudaDevice,
    module: &Module,
    wells: &DeviceWells,
    tissue: &Buffer<f32>,
) -> Result<WellCsr, VoxelError> {
    let dims = problem.grid.dims;
    let voxels = problem.grid.len();
    let [nx, ny, nz] = dims32(dims);
    let arg = wells.arg(device.stream());
    let start = Buffer::<u32>::zeros(device, voxels + 1)?;
    let (counts, fill) = (
        module.function("link_counts")?,
        module.function("link_fill")?,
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
        &tissue.slice,
        &at
    )?;
    Scan::of(module)?.run(device, at, voxels as u64 + 1)?;
    let mut total = [0u32];
    (device
        .stream()
        .memcpy_dtoh(&start.slice.slice(voxels..), &mut total))
    .map_err(|e| cuda_error("the count of the wells' links", e))?;
    device.synchronize()?;
    let links = total[0] as usize;
    debug_assert_eq!(links as u64, problem.wells.sizes().links);
    let index = Buffer::<u32>::zeros(device, links.max(1))?;
    let e = address(&index, device);
    launch!(
        device,
        fill,
        grid3(dims, false),
        &nx,
        &ny,
        &nz,
        &arg,
        &tissue.slice,
        &at,
        &e
    )?;
    Ok(WellCsr { start, index })
}

/// The share of a device's total memory that stays free after a solve that stores the voxels'
/// well links ([`stores_links`]): a tenth.
const LINKS_HEADROOM: u64 = 10;

/// Whether a solve whose wells have the counts `with` stores the voxels' well links, `needed`
/// bytes with them, on a device of `total` bytes of which `free` are free now (the CUDA context
/// and every other process's memory taken): where it has links, their entries and offsets fit 32
/// bits ([`INSIDE_BITS`]), and at least a tenth of `total` stays free after the solve
/// ([`LINKS_HEADROOM`]); else the links are found from the balls at each use, with the same bits.
/// The headroom keeps the room the solve's estimate does not count (its modules, the driver's
/// reservations at the first launches, other processes) for the balls' path, which needs less.
fn stores_links(with: &WellSizes, needed: u64, free: u64, total: u64) -> bool {
    // A link's entry holds its well above 8 bits, a row's start a 32-bit offset.
    let indexed = with.wells < 1 << (32 - INSIDE_BITS) && with.links <= u64::from(u32::MAX);
    with.links > 0 && indexed && needed.saturating_add(total / LINKS_HEADROOM) <= free
}

/// Whether the solve of `problem` with `beads` bead face voxels in `precision` on `device` stores
/// the voxels' well links ([`WellCsr`], [`crate::WellSizes::links`]): with `links` where
/// [`stores_links`] holds for the memory free now, else the links are found from the balls at
/// each use; the solve without them checked to fit first.
///
/// Errors: [`VoxelError::Memory`] where the solve does not fit even without the links;
/// [`VoxelError::Cuda`] where the driver cannot tell the free memory.
fn fitting_wells(
    problem: &PerfusionProblem,
    device: &CudaDevice,
    beads: usize,
    precision: Precision,
    links: bool,
) -> Result<bool, VoxelError> {
    let dims = problem.grid.dims;
    let with = problem.wells.sizes();
    let without = WellSizes { links: 0, ..with };
    device.ensure_fits(
        &solve_part(problem.phase),
        perfusion_bytes(dims, &without, beads, precision),
    )?;
    if !links || with.links == 0 {
        return Ok(false);
    }
    let needed = perfusion_bytes(dims, &with, beads, precision);
    let (free, total) = (device.free_memory()?, device.total_memory());
    let stored = stores_links(&with, needed, free, total);
    let way = if stored {
        "stored"
    } else {
        "found from the balls at each use"
    };
    log::info!(
        "perfusion on the GPU: the wells' {} links {way}: the solve takes {needed} bytes with \
         them of the {free} bytes free, the card {total}",
        with.links
    );
    Ok(stored)
}

/// The device address of `buffer`'s values.
fn address<T>(buffer: &Buffer<T>, device: &CudaDevice) -> u64 {
    // The context does not track the streams' events (`CudaDevice::open`): the address alone.
    buffer.slice.device_ptr(device.stream()).0
}

/// The free voxels beside the beads' faces on the device, whose pressures the imbalance reads:
/// gathered there and downloaded alone.
struct Gathered {
    /// The voxels' positions inside the card's slab, those of [`BeadFaces::voxels`].
    cells: Buffer<u32>,
    /// A pressure per cell of `cells`.
    values: Buffer<f64>,
    /// The values of `values` on the host.
    host: Vec<f64>,
}

impl Gathered {
    /// The voxels `voxels` (their positions in the whole grid) of the card's slab `slab` on
    /// `device`, by their positions inside the slab; `None` where there are none.
    ///
    /// # Panics
    ///
    /// Where a voxel lies outside the slab, or the slab passes 32-bit positions
    /// ([`Slab::fits_32_bits`], checked before the solve).
    fn new(
        device: &CudaDevice,
        slab: &Slab,
        voxels: &[u64],
    ) -> Result<Option<Gathered>, VoxelError> {
        if voxels.is_empty() {
            return Ok(None);
        }
        let local: Vec<u32> = (voxels.par_iter())
            .map(|&v| {
                slab.local(v)
                    .expect("a bead face's voxel of the card's slab")
            })
            .collect();
        let mut cells = Buffer::zeros(device, voxels.len())?;
        (device.stream().memcpy_htod(&local, &mut cells.slice))
            .map_err(|e| cuda_error("the bead faces' voxels", e))?;
        Ok(Some(Gathered {
            cells,
            values: Buffer::zeros(device, voxels.len())?,
            host: vec![0.0; voxels.len()],
        }))
    }

    /// The values of `x` at the cells, on the host.
    fn gather(
        &mut self,
        device: &CudaDevice,
        k: &Kernels,
        x: &Buffer<f64>,
    ) -> Result<&[f64], VoxelError> {
        let m = self.host.len() as u32;
        let (cells, values) = (&self.cells.slice, &mut self.values.slice);
        launch!(
            device,
            k.gather,
            linear(m as usize, BLOCK),
            &m,
            cells,
            &x.slice,
            values
        )?;
        (device
            .stream()
            .memcpy_dtoh(&self.values.slice, &mut self.host))
        .map_err(|e| cuda_error("the bead faces' pressures from the device", e))?;
        device.synchronize()?;
        Ok(&self.host)
    }
}

/// The slots of the conjugate gradient's vectors.
const X: usize = 0;
/// The residual (swapped with `Z` where the true residual replaces the recurrence's).
const R0: usize = 1;
/// The preconditioned residual.
const Z0: usize = 2;
/// The search direction.
const P: usize = 3;
/// The operator times the search direction.
const Q: usize = 4;
/// The right-hand side.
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
    /// The operator's diagonal and faces in double: the finest level's coefficients.
    op: Coefficients<f64>,
    /// The multigrid's levels, the finest first.
    levels: Vec<Level<R>>,
    /// The coefficients of the coarse levels, those of `levels[1..]`.
    coarse: Vec<Coefficients<R>>,
    /// The vectors' tissue parts, by slot.
    t: [Buffer<f64>; 6],
    /// The vectors' node parts, by slot.
    n: [Vec<f64>; 6],
    /// The wells.
    wells: Option<Wells>,
    /// The faces of the beads, whose flows the imbalance sums.
    faces: BeadFaces,
    /// The volume source's flow into the domain, which the imbalance counts ([`Tissue::source`]).
    source: f64,
    /// The free voxels of `faces` on the device.
    gathered: Option<Gathered>,
    /// The dot product's sums per brick of the grid ([`crate::reduce`]).
    partial: Buffer<f64>,
    /// The dot product.
    out: Buffer<f64>,
    /// The magnitudes of the tissue's rows summed per block of [`SUM_BLOCK`] voxels.
    blocks: Buffer<f64>,
    /// The magnitudes of the tissue's rows and of the wells' couplings.
    magnitudes: Buffer<f64>,
    /// The right-hand side and the solution of a tree solve, a value per node.
    rhs_n: Vec<f64>,
    /// The first tree solve's node values.
    first_n: Vec<f64>,
    /// The thread that drops the host's tissue block after the build, joined in
    /// [`Gpu::finish`] or, where the solve fails, when the solve is dropped.
    tissue_drop: TissueDrop,
}

/// The thread that drops the host's tissue block once it is on the device ([`Gpu::new`]), if
/// one runs: joined by [`TissueDrop::join`] or on drop, so it never outlives the solve, on an
/// error's path as on success.
#[derive(Default)]
struct TissueDrop(Option<std::thread::JoinHandle<()>>);

impl TissueDrop {
    /// Drops `tissue` on a thread of its own; where no thread starts, here.
    fn spawn(tissue: Tissue) -> Self {
        let builder = std::thread::Builder::new().name("perfusion-tissue-drop".into());
        TissueDrop(builder.spawn(move || drop(tissue)).ok())
    }

    /// Waits until the block is dropped.
    fn join(&mut self) {
        if let Some(dropping) = self.0.take() {
            // A drop does not panic; were it to, the block is gone with the thread all the same.
            let _ = dropping.join();
        }
    }
}

impl Drop for TissueDrop {
    fn drop(&mut self) {
        self.join();
    }
}

/// The buffers of a solve kept on the device after it ([`solve_timed`]), of a value per voxel in
/// double: the voxels' pressures, those of the solution's [`PerfusionSolution::tissue_pa`], and
/// three buffers whose values are left undefined, for the faces' conductances
/// ([`DevicePerfusion`]).
pub(crate) struct Kept {
    /// The voxels' pressures.
    pressure: Buffer<f64>,
    /// Three buffers of a value per voxel.
    spare: [Buffer<f64>; 3],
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
/// The device memory the solve needs ([`perfusion_bytes`]) is checked against the free memory
/// before anything is read or allocated.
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
    let (solution, kept, _) = solve_timed(problem, device, precision, tolerances, true)?;
    drop(kept);
    device.synchronize()?;
    Ok(solution)
}

/// [`solve`] with the buffers it keeps on the device ([`Kept`]), every other buffer of the solve
/// freed, and its wall times; the voxels' well links stored where they fit with `links`
/// ([`fitting_wells`]), else found from the balls at each use, with the same bits.
///
/// Errors: those of [`solve`].
pub(crate) fn solve_timed(
    problem: &PerfusionProblem,
    device: &CudaDevice,
    precision: Precision,
    tolerances: &Tolerances,
    links: bool,
) -> Result<(PerfusionSolution, Kept, Times), VoxelError> {
    let slab = one_card_slab(problem.grid.dims)?;
    let faces = BeadFaces::new(problem);
    let beads = faces.voxels.len();
    let links = fitting_wells(problem, device, beads, precision, links)?;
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
    let (solution, kept) = solved?;
    freed?;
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
    let faces = BeadFaces::new(problem);
    let beads = faces.voxels.len();
    let links = fitting_wells(problem, device, beads, Precision::Double, true)?;
    check_launch_dims(problem.grid.dims)?;
    let checked = Gpu::<f64>::new(problem, device, &slab, faces, links).and_then(|mut gpu| {
        upload(device, &x.t, &mut gpu.t[X])?;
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
/// faces towards `+x`, `+y` and `+z` in double on the device (the problem's, those to a bead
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
        let voxels = solution.tissue_pa.len();
        let kept = Kept {
            pressure: Buffer::from_host(device, &solution.tissue_pa)?,
            spare: [
                Buffer::zeros(device, voxels)?,
                Buffer::zeros(device, voxels)?,
                Buffer::zeros(device, voxels)?,
            ],
        };
        DevicePerfusion::of(problem, solution, kept, device)
    }

    /// The perfusion `solution` of `problem` whose voxels' pressures are on `device` in the
    /// buffers `kept` (those of [`PerfusionSolution::tissue_pa`]), with the problem's face
    /// conductances uploaded into its spare buffers ([`DevicePerfusion::upload`]).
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
            spare: mut conductance,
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
        for (face_g, into) in problem.face_g.iter().zip(&mut conductance) {
            upload(device, face_g, into)?;
        }
        device.synchronize()?;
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
/// pressures on the device, which it computed there, and the problem's face conductances copied
/// into three buffers the solve kept, its other buffers freed ([`DevicePerfusion`]): the solve's
/// operator holds the conductances masked to its unknowns.
///
/// Errors: those of [`solve`] and of [`DevicePerfusion::upload`].
pub(crate) fn solve_on_device(
    problem: &PerfusionProblem,
    device: &CudaDevice,
    precision: Precision,
    tolerances: &Tolerances,
) -> Result<(PerfusionSolution, DevicePerfusion), VoxelError> {
    let (solution, kept, _) = solve_timed(problem, device, precision, tolerances, true)?;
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
    /// ([`one_card_slab`]), the voxels' well links stored with `links`: the levels built, the
    /// vectors at 0.
    fn new(
        problem: &'a PerfusionProblem,
        device: &'a CudaDevice,
        slab: &Slab,
        faces: BeadFaces,
        links: bool,
    ) -> Result<Self, VoxelError> {
        let start = Instant::now();
        let tree = TreeSolver::new(&problem.graph, &cpu::held(problem), &problem.root_pa)?;
        let tissue = Tissue::new(problem, cpu::well_diagonal(problem));
        let nodes = Nodes::new(problem);
        let k = Kernels::load(device, R::PRECISION)?;
        let all = level_dims(problem.grid.dims);
        let voxels = problem.grid.len();
        let zeros = || Buffer::<f64>::zeros(device, voxels);
        let t = [zeros()?, zeros()?, zeros()?, zeros()?, zeros()?, zeros()?];
        let op = Coefficients::zeros(device, voxels)?;
        let levels = (all.iter())
            .map(|&d| Level::zeros(device, d))
            .collect::<Result<Vec<_>, _>>()?;
        let coarse = (all[1..].iter())
            .map(|d| Coefficients::zeros(device, d.iter().product()))
            .collect::<Result<Vec<_>, _>>()?;
        let wells = Wells::new(problem, device, R::PRECISION, links)?;
        let gathered = Gathered::new(device, slab, &faces.voxels)?;
        let nodes_len = problem.graph.nodes.len();
        let mut gpu = Gpu {
            problem,
            device,
            k,
            nodes,
            tree,
            op,
            levels,
            coarse,
            t,
            n: std::array::from_fn(|_| vec![0.0; nodes_len]),
            wells,
            faces,
            source: tissue.source,
            gathered,
            partial: Buffer::zeros(device, brick_count(problem.grid.dims).max(1))?,
            out: Buffer::zeros(device, 1)?,
            blocks: Buffer::zeros(device, voxels.div_ceil(SUM_BLOCK).max(1))?,
            magnitudes: Buffer::zeros(device, 2)?,
            rhs_n: vec![0.0; nodes_len],
            first_n: vec![0.0; nodes_len],
            tissue_drop: TissueDrop::default(),
        };
        gpu.build(&tissue)?;
        gpu.n[B].copy_from_slice(&gpu.nodes.rhs);
        // The solve holds all its buffers now: what the driver has left.
        device.synchronize()?;
        device.note_free_memory()?;
        // The tissue block is on the device: the host's copy goes on a thread of its own, as
        // giving back its pages takes a while, joined before the solution's pressures are
        // allocated ([`Gpu::finish`]), or when the solve is dropped on an error. Where no thread
        // starts, the closure and the block with it are dropped here.
        gpu.tissue_drop = TissueDrop::spawn(tissue);
        log::debug!(
            "perfusion on the GPU: the system built in {:.3} s",
            start.elapsed().as_secs_f64()
        );
        Ok(gpu)
    }

    /// The operator's coefficients from the tissue block `tissue` and the faces of the problem,
    /// the coarse levels from them, and the right-hand side into slot `B`. The finest level's
    /// held faces and wells pass through the slots `R0` and `Z0`, left at 0.
    fn build(&mut self, tissue: &Tissue) -> Result<(), VoxelError> {
        let device = self.device;
        let k = &self.k;
        let dims = self.problem.grid.dims;
        let [nx, ny, nz] = dims32(dims);
        let voxels = grid3(dims, false);
        upload(device, &tissue.diag, &mut self.op.diag)?;
        for d in 0..3 {
            upload(device, &self.problem.face_g[d], &mut self.op.face[d])?;
            let axis = d as u32;
            let (diag, face) = (&self.op.diag.slice, &mut self.op.face[d].slice);
            launch!(
                device,
                k.mask_faces,
                voxels,
                &nx,
                &ny,
                &nz,
                &axis,
                diag,
                face
            )?;
        }
        upload(device, &tissue.held, &mut self.t[R0])?;
        if !tissue.well.is_empty() {
            upload(device, &tissue.well, &mut self.t[Z0])?;
        }
        for l in 1..self.levels.len() {
            // The bead voxels are cells of the finest level, beside the free voxels; on the
            // coarser levels the held faces lie inside the cells and scale as the faces.
            let held_scale: f64 = if l == 1 { 1.0 } else { 0.5 };
            let (finer, coarser) = self.levels.split_at_mut(l);
            let (fine, level) = (&finer[l - 1], &mut coarser[0]);
            let [fx, fy, fz] = dims32(fine.dims);
            let [cx, cy, cz] = dims32(level.dims);
            let cfg = grid3(level.dims, false);
            let (done, rest) = self.coarse.split_at_mut(l - 1);
            let into = &mut rest[0];
            let [c0, c1, c2] = &mut into.face;
            let (out_x, out_b) = (&mut level.x.slice, &mut level.b.slice);
            if l == 1 {
                let f = &self.op.face;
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
                    &f[0].slice,
                    &f[1].slice,
                    &f[2].slice,
                    &self.t[R0].slice,
                    &self.t[Z0].slice,
                    &mut c0.slice,
                    &mut c1.slice,
                    &mut c2.slice,
                    &mut *out_x,
                    &mut *out_b,
                )?;
            } else {
                let f = &done[l - 2].face;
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
                    &f[0].slice,
                    &f[1].slice,
                    &f[2].slice,
                    &fine.x.slice,
                    &fine.b.slice,
                    &mut c0.slice,
                    &mut c1.slice,
                    &mut c2.slice,
                    &mut *out_x,
                    &mut *out_b,
                )?;
            }
            launch!(
                device,
                k.coarse_diag,
                cfg,
                &cx,
                &cy,
                &cz,
                &c0.slice,
                &c1.slice,
                &c2.slice,
                &*out_x,
                &*out_b,
                &mut into.diag.slice,
            )?;
        }
        for level in &mut self.levels {
            level.x.zero()?;
            level.b.zero()?;
        }
        self.t[R0].zero()?;
        self.t[Z0].zero()?;
        upload(device, &tissue.rhs, &mut self.t[B])
    }

    /// The dot product of the vectors in slots `a` and `b`: the tissue's part on the device, a
    /// plain sum per brick of the grid combined in the fixed tree ([`crate::reduce`]), then the
    /// nodes' on the host.
    fn dot(&mut self, a: usize, b: usize) -> Result<f64, VoxelError> {
        let kernels = [&self.k.brick_dot, &self.k.dot_tree];
        let (ta, tb) = (&self.t[a].slice, &self.t[b].slice);
        let dims = self.problem.grid.dims;
        let scratch = (&mut self.partial, &mut self.out);
        let tissue = grid_dot(self.device, kernels, dims, [ta, tb], scratch)?;
        Ok(tissue + cpu::dot(&self.n[a], &self.n[b]))
    }

    /// `slot y += alpha slot x`.
    fn add_scaled(&mut self, alpha: f64, x: usize, y: usize) -> Result<(), VoxelError> {
        let n = self.t[x].slice.len() as u64;
        let (tx, ty) = two(&mut self.t, x, y);
        let cfg = linear(n as usize, BLOCK);
        launch!(
            self.device,
            self.k.axpy,
            cfg,
            &n,
            &alpha,
            &tx.slice,
            &mut ty.slice
        )?;
        let (nx, ny) = two(&mut self.n, x, y);
        (ny.par_iter_mut().zip(nx.par_iter())).for_each(|(a, b)| *a += alpha * b);
        Ok(())
    }

    /// `slot y = slot x + beta slot y`.
    fn scale_and_add(&mut self, beta: f64, x: usize, y: usize) -> Result<(), VoxelError> {
        let n = self.t[x].slice.len() as u64;
        let (tx, ty) = two(&mut self.t, x, y);
        let cfg = linear(n as usize, BLOCK);
        launch!(
            self.device,
            self.k.xpby,
            cfg,
            &n,
            &tx.slice,
            &beta,
            &mut ty.slice
        )?;
        let (nx, ny) = two(&mut self.n, x, y);
        (ny.par_iter_mut().zip(nx.par_iter())).for_each(|(a, b)| *a = b + beta * *a);
        Ok(())
    }

    /// `slot y = slot x`.
    fn copy(&mut self, x: usize, y: usize) -> Result<(), VoxelError> {
        let (tx, ty) = two(&mut self.t, x, y);
        (self.device.stream().memcpy_dtod(&tx.slice, &mut ty.slice))
            .map_err(|e| cuda_error("a copy on the device", e))?;
        let (nx, ny) = two(&mut self.n, x, y);
        ny.copy_from_slice(nx);
        Ok(())
    }

    /// `slot y = A slot x`.
    fn apply(&mut self, x: usize, y: usize) -> Result<(), VoxelError> {
        let device = self.device;
        if let Some(wells) = &mut self.wells {
            wells.upload_nodes(device, self.problem, &self.n[x], false)?;
        }
        let dims = self.problem.grid.dims;
        let [nx, ny, nz] = dims32(dims);
        let (tx, ty) = two(&mut self.t, x, y);
        let (k, op) = (&self.k, &self.op);
        launch!(
            device,
            k.apply,
            grid3(dims, false),
            &nx,
            &ny,
            &nz,
            &op.diag.slice,
            &op.face[0].slice,
            &op.face[1].slice,
            &op.face[2].slice,
            &tx.slice,
            &mut ty.slice,
        )?;
        if let Some(wells) = &mut self.wells {
            let at = [0, address(ty, device), 0];
            wells.to_voxels(device, dims, false, at)?;
            wells.sums(device, address(tx, device), FLOW)?;
        }
        let (nx, ny) = two(&mut self.n, x, y);
        self.nodes.apply(nx, ny);
        if let Some(wells) = &self.wells {
            for (well, sum) in self.problem.wells.wells().iter().zip(&wells.host_sums) {
                ny[well.node as usize] -= sum;
            }
        }
        Ok(())
    }

    /// `slot z = M^-1 slot r`: a tree solve, the V-cycle of the tissue, a tree solve.
    fn precondition(&mut self, r: usize, z: usize) -> Result<(), VoxelError> {
        let device = self.device;
        let has_nodes = !self.n[r].is_empty();
        if has_nodes {
            self.rhs_n.copy_from_slice(&self.n[r]);
            self.tree.solve_in_place(&mut self.rhs_n, &mut self.first_n);
        }
        let n = self.t[r].slice.len() as u64;
        let k = &self.k;
        let level = &mut self.levels[0];
        let (tr, tz) = two(&mut self.t, r, z);
        launch!(
            device,
            k.load_b,
            linear(n as usize, BLOCK),
            &n,
            &tr.slice,
            &mut level.b.slice
        )?;
        if let Some(wells) = &mut self.wells {
            wells.upload_nodes(device, self.problem, &self.first_n, false)?;
            let at = [address(tr, device), 0, address(&level.b, device)];
            wells.to_voxels(device, self.problem.grid.dims, true, at)?;
        }
        level.x.zero()?;
        cycle(device, k, &self.op, &self.coarse, &mut self.levels, 0)?;
        let level = &self.levels[0];
        let cfg = linear(n as usize, BLOCK);
        launch!(device, k.store_x, cfg, &n, &level.x.slice, &mut tz.slice)?;
        if has_nodes {
            self.rhs_n.copy_from_slice(&self.n[r]);
            if let Some(wells) = &mut self.wells {
                wells.sums(device, address(tz, device), FLOW)?;
                for (well, sum) in self.problem.wells.wells().iter().zip(&wells.host_sums) {
                    self.rhs_n[well.node as usize] += sum;
                }
            }
            let (_, nz) = two(&mut self.n, r, z);
            self.tree.solve_in_place(&mut self.rhs_n, nz);
        }
        Ok(())
    }

    /// `S = sum_i (|A| |x| + |b|)_i` over the unknowns at the pressures of slot `X`
    /// ([`super::Tolerances`]) with the CPU's bits ([`cpu::check_at`]): the tissue's rows summed
    /// on the device in the CPU's blocks and order, the wells' couplings there per well and over
    /// the wells in their order, both downloaded at once; the nodes' rows on the host, as on the
    /// CPU.
    fn magnitude(&mut self) -> Result<f64, VoxelError> {
        let device = self.device;
        let dims = self.problem.grid.dims;
        let [nx, ny, nz] = dims32(dims);
        let op = &self.op;
        let block = SUM_BLOCK as u32;
        let blocks = self.blocks.slice.len();
        let (tx, tb) = (&self.t[X].slice, &self.t[B].slice);
        launch!(
            device,
            self.k.magnitude_blocks,
            linear(blocks, BLOCK_SUM_THREADS),
            &nx,
            &ny,
            &nz,
            &block,
            &op.diag.slice,
            &op.face[0].slice,
            &op.face[1].slice,
            &op.face[2].slice,
            tx,
            tb,
            &mut self.blocks.slice,
        )?;
        let at = address(&self.magnitudes, device);
        // From -0, as `Iterator::sum` adds the blocks' sums (`super::sum_blocks`).
        self.sum_in_order(address(&self.blocks, device), blocks as u64, -0.0, at)?;
        let mut magnitudes = [0.0; 2];
        if let Some(wells) = &mut self.wells {
            wells.upload_nodes(device, self.problem, &self.n[X], true)?;
            wells.sums_on_device(device, address(&self.t[X], device), MAGNITUDE)?;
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
    /// with the CPU's bits ([`cpu::check_at`]): the pressures of the bead faces' voxels gathered
    /// on the device and downloaded alone, the magnitudes summed on the device
    /// ([`Gpu::magnitude`]).
    fn check(&mut self) -> Result<(balance::Balance, f64), VoxelError> {
        let pressures = match &mut self.gathered {
            Some(gathered) => gathered.gather(self.device, &self.k, &self.t[X])?,
            None => &[],
        };
        let source = self.source;
        let balance = balance::balance(self.problem, &self.faces, source, &self.n[X], pressures);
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

    /// The true relative residual `|b - A x| / |b|` of slot `X` into slot `out` (with `Q`).
    fn true_residual(&mut self, out: usize, b_norm: f64) -> Result<f64, VoxelError> {
        self.apply(X, Q)?;
        self.copy(B, out)?;
        self.add_scaled(-1.0, Q, out)?;
        Ok(self.dot(out, out)?.sqrt() / b_norm)
    }

    /// The error of a conjugate gradient that `what` at the iterate of slot `X`, with its true
    /// relative residual (past the residual's convergence the recurrence's departs from it),
    /// computed into slot `scratch` (with `Q`), which the error ends the use of.
    fn failure(
        &mut self,
        what: String,
        scratch: usize,
        b_norm: f64,
        tolerances: &Tolerances,
    ) -> VoxelError {
        let residual = match self.true_residual(scratch, b_norm) {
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
    /// tolerance, and then on the host from the pressures of the bead faces' voxels alone,
    /// gathered on the device ([`Gathered`]). From then on every iteration checks both while
    /// the imbalance falls, until [`cpu::IMBALANCE_ITERATIONS`] iterations have not lowered it
    /// below 0.9 times its lowest ([`Convergence`]), the recurrence's residual replaced only at
    /// the end of a window. The pressures of every voxel are downloaded once, for the solution.
    fn solve(
        mut self,
        tolerances: &Tolerances,
        times: &mut Times,
    ) -> Result<(PerfusionSolution, Kept), VoxelError> {
        let rtol = tolerances.residual;
        let mut imbalance_tolerance = tolerances.imbalance;
        let start = Instant::now();
        let b_norm = self.dot(B, B)?.sqrt();
        let mut iterations = 0;
        let mut residual = 0.0;
        if b_norm > 0.0 {
            let (mut r, mut z) = (R0, Z0);
            self.copy(B, r)?;
            self.precondition(r, z)?;
            self.copy(z, P)?;
            let mut rz = self.dot(r, z)?;
            // The true relative residual at the start of the current window.
            let mut window_start = 1.0;
            let mut convergence = Convergence::default();
            loop {
                iterations += 1;
                self.apply(P, Q)?;
                let pq = self.dot(P, Q)?;
                if !(pq > 0.0 && pq.is_finite()) {
                    let what = format!("broke down at iteration {iterations} (p A p = {pq:e})");
                    return Err(self.failure(what, z, b_norm, tolerances));
                }
                let alpha = rz / pq;
                self.add_scaled(alpha, P, X)?;
                self.add_scaled(-alpha, Q, r)?;
                let window_end = iterations % STAGNATION_WINDOW == 0;
                let recurrence = self.dot(r, r)?.sqrt();
                let converged = convergence.residual_converged();
                if recurrence <= rtol * b_norm || window_end || converged {
                    // The true residual into `z`; it replaces the recurrence's as on the CPU.
                    residual = self.true_residual(z, b_norm)?;
                    if window_end || !converged {
                        std::mem::swap(&mut r, &mut z);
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
                            return Err(self.failure(what, z, b_norm, tolerances));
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
                    return Err(self.failure(what, z, b_norm, tolerances));
                }
                self.precondition(r, z)?;
                let rz_next = self.dot(r, z)?;
                self.scale_and_add(rz_next / rz, z, P)?;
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
    /// pressures in place (a bead voxel's its bead's, NaN where no unknown) and downloaded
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
        // The voxels' bead tags, a byte each, in the memory of slot `Q`, free now; none without
        // beads.
        let mut tags_at = 0;
        if !problem.bead_tag.is_empty() {
            tags_at = address(&self.t[Q], device);
            let stream = device.stream().cu_stream();
            // SAFETY: slot `Q` holds 8 bytes per voxel, a tag a byte; the tags are read only by
            // the kernel below, which the stream runs after the copy.
            unsafe { result::memcpy_htod_async(tags_at, &problem.bead_tag, stream) }
                .map_err(|e| cuda_error("the bead tags to the device", e))?;
        }
        let [_, bead1, bead2, bead3] = problem.bead_pa;
        let n = voxels as u64;
        launch!(
            device,
            self.k.pressures,
            linear(voxels, BLOCK),
            &n,
            &self.op.diag.slice,
            &tags_at,
            &bead1,
            &bead2,
            &bead3,
            &mut self.t[X].slice
        )?;
        let mut terminal_flow = vec![0.0; problem.graph.terminals.len()];
        if let Some(wells) = &mut self.wells {
            wells.upload_nodes(device, problem, &self.n[X], false)?;
            wells.sums(device, address(&self.t[X], device), TERMINAL)?;
            for (well, sum) in problem.wells.wells().iter().zip(&wells.host_sums) {
                terminal_flow[well.terminal as usize] += sum;
            }
        }
        // The host's tissue block is gone before its peak's other part, the pressures, comes.
        self.tissue_drop.join();
        // Zero bits are 0.0: every value is written by the download.
        let mut tissue_pa = Arc::<[f64]>::from(vec![0.0; 0]);
        if voxels > 0 {
            // SAFETY: zero bits are a valid f64, 0.0.
            tissue_pa = unsafe { Arc::<[f64]>::new_zeroed_slice(voxels).assume_init() };
            let into = Arc::get_mut(&mut tissue_pa).expect("a new Arc");
            download_staged(device, address(&self.t[X], device), into)?;
        }
        // Slot `X` is the first.
        const _: () = assert!(X == 0);
        let Gpu {
            t: [pressure, ..],
            n: [node_pa, ..],
            faces,
            source,
            op,
            ..
        } = self;
        let kept = Kept {
            pressure,
            spare: op.face,
        };
        let pressures = cpu::Pressures {
            tissue_pa,
            node_pa,
            terminal_flow,
        };
        let solution = cpu::solution_of(
            problem,
            &faces,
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
fn half_sweep<R: Real>(
    device: &CudaDevice,
    k: &Kernels,
    coeffs: Coeffs<R>,
    level: &mut Level<R>,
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
        [&level.b.slice, &mut level.x.slice]
    )
}

/// The V-cycle of the first of `levels`, level `l` of the multigrid, on its right-hand side from
/// its iterate, the coarser levels below it: the CPU's ([`super::multigrid::Multigrid`]). `op`
/// holds the finest level's coefficients and `coarse` those of the coarse levels.
fn cycle<R: Real>(
    device: &CudaDevice,
    k: &Kernels,
    op: &Coefficients<f64>,
    coarse: &[Coefficients<R>],
    levels: &mut [Level<R>],
    l: usize,
) -> Result<(), VoxelError> {
    let coeffs = if l == 0 {
        Coeffs::Fine(op)
    } else {
        Coeffs::Coarse(&coarse[l - 1])
    };
    let (level, coarser) = levels.split_first_mut().expect("a level");
    let [nx, ny, nz] = dims32(level.dims);
    let Some(next) = coarser.first_mut() else {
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
            [&level.b.slice, &mut level.x.slice]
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
        [&level.b.slice, &level.x.slice, &mut next.b.slice]
    )?;
    next.x.zero()?;
    cycle(device, k, op, coarse, coarser, l + 1)?;
    let next = &coarser[0];
    let cfg = grid3(level.dims, false);
    match coeffs {
        Coeffs::Fine(c) => launch!(
            device,
            k.prolong.fine,
            cfg,
            &nx,
            &ny,
            &nz,
            &cx,
            &cy,
            &c.diag.slice,
            &next.x.slice,
            &mut level.x.slice,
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
            &c.diag.slice,
            &next.x.slice,
            &mut level.x.slice,
        )?,
    }
    for _ in 0..SMOOTHING_SWEEPS {
        half_sweep(device, k, coeffs, level, 1)?;
        half_sweep(device, k, coeffs, level, 0)?;
    }
    Ok(())
}

/// The module of the solver's vector kernels on `device`, in double whatever the multigrid's
/// precision.
///
/// Errors: [`VoxelError::Cuda`] where NVRTC or the driver fail.
fn vector_module(device: &CudaDevice) -> Result<Arc<Module>, VoxelError> {
    device.module(
        "vector",
        &format!("{REDUCE}\n{VECTOR}"),
        Precision::Double,
        &[],
    )
}

/// The dot product of the vectors `a` and `b` over the voxels of a grid of `dims` voxels on
/// `device`: a plain sum per brick of the grid (`kernels`: `brick_dot`) combined in the fixed
/// tree on the device (`dot_tree`), the scratch `partial` (a value per brick) and `out`.
///
/// Errors: [`VoxelError::Cuda`] where a launch or the copy fails.
fn grid_dot(
    device: &CudaDevice,
    kernels: [&CudaFunction; 2],
    dims: [usize; 3],
    [a, b]: [&CudaSlice<f64>; 2],
    (partial, out): (&mut Buffer<f64>, &mut Buffer<f64>),
) -> Result<f64, VoxelError> {
    let [brick_dot, dot_tree] = kernels;
    let bricks = brick_count(dims);
    let [nx, ny, nz] = dims.map(|n| n as u64);
    launch!(
        device,
        brick_dot,
        linear(LANES * bricks, BLOCK),
        &nx,
        &ny,
        &nz,
        a,
        b,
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
        dot_tree,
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
    let vector = vector_module(device)?;
    let kernels = [vector.function("brick_dot")?, vector.function("dot_tree")?];
    let (a, b) = (Buffer::from_host(device, a)?, Buffer::from_host(device, b)?);
    let mut partial = Buffer::zeros(device, brick_count(dims).max(1))?;
    let mut out = Buffer::zeros(device, 1)?;
    let scratch = (&mut partial, &mut out);
    grid_dot(
        device,
        [&kernels[0], &kernels[1]],
        dims,
        [&a.slice, &b.slice],
        scratch,
    )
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
/// kernel is the module's of the wells, [`Wells::new`]).
pub(crate) fn ball_parts(
    problem: &PerfusionProblem,
    device: &CudaDevice,
    (x_t, x_n): (&[f64], &[f64]),
    term: BallTerm,
) -> Result<(Vec<f64>, Vec<f64>), VoxelError> {
    let Some(mut wells) = Wells::new(problem, device, Precision::Double, false)? else {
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
    use super::{INSIDE_BITS, WellSizes, stores_links};

    /// Wells of `wells` balls and `links` links.
    fn sizes(wells: u64, links: u64) -> WellSizes {
        WellSizes {
            wells,
            links,
            ..WellSizes::default()
        }
    }

    #[test]
    fn the_links_are_stored_only_with_a_tenth_of_the_card_free_after() {
        // A card of 1000 bytes, 900 free: a solve of 800 leaves exactly a tenth.
        let (total, free) = (1000, 900);
        let with = sizes(3, 50);
        assert!(stores_links(&with, 800, free, total));
        assert!(
            !stores_links(&with, 801, free, total),
            "a byte into the headroom"
        );
        assert!(
            !stores_links(&with, 900, free, total),
            "fits, but no headroom"
        );
        assert!(!stores_links(&with, 2000, free, total), "does not fit");
        // Set 1000 trees at 100 um on an RTX 4090, measured: the card's total and the memory
        // free at solve time (its context taken) from the run's log on hu-gpu, "the wells'
        // 672773679 links found from the balls at each use: the solve takes 22940745728 bytes
        // with them of the 24836308992 bytes free, the card 25250627584". In single the links
        // leave 1.9e9 bytes, 7.5 % of the card; without them the solve's 1.94e10 bytes leave more
        // than a tenth.
        let (card, free) = (25_250_627_584, 24_836_308_992);
        let set_1000 = sizes(3003, 672_773_679);
        assert!(!stores_links(&set_1000, 22_940_745_728, free, card));
        assert!(stores_links(&set_1000, 19_440_599_040, free, card));
    }

    #[test]
    fn the_links_are_not_stored_where_there_are_none_or_they_pass_32_bits() {
        let (total, free) = (1000, 1000);
        assert!(!stores_links(&sizes(3, 0), 10, free, total), "no links");
        let most = 1u64 << (32 - INSIDE_BITS);
        assert!(stores_links(&sizes(most - 1, 50), 10, free, total));
        assert!(
            !stores_links(&sizes(most, 50), 10, free, total),
            "a well past 24 bits"
        );
        let offsets = u64::from(u32::MAX);
        assert!(stores_links(&sizes(3, offsets), 10, free, total));
        assert!(
            !stores_links(&sizes(3, offsets + 1), 10, free, total),
            "an offset past 32 bits"
        );
    }
}
