//! The perfusion solve on a CUDA device: the CPU's preconditioned conjugate gradient
//! ([`super::cpu`]), its tissue vectors on the device.
//!
//! The conjugate gradient runs in double: its vectors over the tissue are on the device, a value
//! per cell of the multigrid's padded grid (the padding cells are no unknowns and stay 0), and
//! its vectors over the trees' nodes on the host, as is the exact tree solve. Each operator
//! application and each preconditioner application moves only the values at the wells' voxels
//! between them. The preconditioner's V-cycle runs in the precision's `REAL` with the CPU's rules
//! (`kernels/multigrid.cu`); in single precision the outer conjugate gradient, whose operator is
//! that of the double precision problem, refines its result to the double precision tolerance.
//!
//! Every reduction on the device has a fixed shape (`kernels/vector.cu`) and every other kernel
//! writes each value from the same reads, so the solve is the same bit for bit on every run of
//! the same build on the same device; the host's parts run as on the CPU.

use cudarc::driver::{CudaFunction, DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits};
use rayon::prelude::*;

use super::cpu::{self, MAX_ITERATIONS, Nodes, Pair, Rows, STAGNATION_FACTOR, STAGNATION_WINDOW};
use super::multigrid::{COARSEST_HALF_SWEEPS, SMOOTHING_SWEEPS, level_dims};
use super::tree::TreeSolver;
use super::{PerfusionSolution, Tissue};
use crate::cuda::memory::{Buffer, DOT_BLOCKS, perfusion_bytes};
use crate::cuda::{CudaDevice, check_launch_dims, cuda_error, grid3, linear};
use crate::{PerfusionProblem, Precision, VoxelError};

/// The source of the conjugate gradient's double precision vectors and operator.
const VECTOR: &str = include_str!("../../kernels/vector.cu");

/// The source of the multigrid, compiled per precision.
const MULTIGRID: &str = include_str!("../../kernels/multigrid.cu");

/// The threads of a block of the dot product's first pass (`DOT_THREADS` of `vector.cu`).
const DOT_THREADS: u32 = 256;

/// The threads of the coarsest level's block (`COARSEST_THREADS` of `multigrid.cu`).
const COARSEST_THREADS: u32 = 512;

/// The threads of a block of the kernels over a vector.
const BLOCK: u32 = 256;

/// The floating point type of a precision's multigrid on the device.
trait Real: DeviceRepr + ValidAsZeroBits + Copy + Send + Sync + 'static {
    /// The precision.
    const PRECISION: Precision;
}

impl Real for f32 {
    const PRECISION: Precision = Precision::Single;
}

impl Real for f64 {
    const PRECISION: Precision = Precision::Double;
}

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

/// The kernels of the solve.
struct Kernels {
    /// `vector.cu`: the operator.
    apply: CudaFunction,
    /// `y += a x`.
    axpy: CudaFunction,
    /// `y = x + b y`.
    xpby: CudaFunction,
    /// The dot product's first pass.
    dot_partial: CudaFunction,
    /// The dot product's second pass.
    dot_final: CudaFunction,
    /// The values at the wells' cells.
    gather: CudaFunction,
    /// The wells' values taken from their cells.
    scatter_sub: CudaFunction,
    /// A grid's values into the padded grid.
    pad: CudaFunction,
    /// The padded grid's values into the grid.
    unpad: CudaFunction,
    /// The operator's faces closed between unknowns and others.
    mask_faces_f64: CudaFunction,
    /// `multigrid.cu`: a grid's values into the padded finest level.
    pad_real: CudaFunction,
    /// A level's faces closed between unknowns and others.
    mask_faces: CudaFunction,
    /// The faces, held faces and wells of a coarse level.
    coarsen: CudaFunction,
    /// The diagonal of a coarse level.
    coarse_diag: CudaFunction,
    /// The finest level's right-hand side.
    load_b: CudaFunction,
    /// The wells' flows into it.
    load_wells: CudaFunction,
    /// The finest level's iterate out.
    store_x: CudaFunction,
    /// A red-black half sweep.
    half_sweep: CudaFunction,
    /// The residual restricted to the coarser level.
    residual_restrict: CudaFunction,
    /// The coarse correction.
    prolong: CudaFunction,
    /// The coarsest level's solve.
    coarsest: CudaFunction,
}

impl Kernels {
    /// The kernels on `device`, the multigrid's in `precision`.
    fn load(device: &CudaDevice, precision: Precision) -> Result<Kernels, VoxelError> {
        let vector = device.module("vector", VECTOR, Precision::Double)?;
        let multigrid = device.module("multigrid", MULTIGRID, precision)?;
        Ok(Kernels {
            apply: vector.function("apply")?,
            axpy: vector.function("axpy")?,
            xpby: vector.function("xpby")?,
            dot_partial: vector.function("dot_partial")?,
            dot_final: vector.function("dot_final")?,
            gather: vector.function("gather")?,
            scatter_sub: vector.function("scatter_sub")?,
            pad: vector.function("pad")?,
            unpad: vector.function("unpad")?,
            mask_faces_f64: vector.function("mask_faces_f64")?,
            pad_real: multigrid.function("pad_real")?,
            mask_faces: multigrid.function("mask_faces")?,
            coarsen: multigrid.function("coarsen")?,
            coarse_diag: multigrid.function("coarse_diag")?,
            load_b: multigrid.function("load_b")?,
            load_wells: multigrid.function("load_wells")?,
            store_x: multigrid.function("store_x")?,
            half_sweep: multigrid.function("half_sweep")?,
            residual_restrict: multigrid.function("residual_restrict")?,
            prolong: multigrid.function("prolong")?,
            coarsest: multigrid.function("coarsest")?,
        })
    }
}

/// A level of the multigrid on the device.
struct Level<R> {
    /// The cells along each axis.
    dims: [usize; 3],
    /// The diagonal, 0 where the cell is no unknown.
    diag: Buffer<R>,
    /// The conductances to the neighbours along `+x`, `+y` and `+z`.
    face: [Buffer<R>; 3],
    /// The iterate; the held faces' conductances while the levels are built.
    x: Buffer<R>,
    /// The right-hand side; the wells' conductances while the levels are built.
    b: Buffer<R>,
}

impl<R: Real> Level<R> {
    /// A level of `dims` cells, every value 0.
    fn zeros(device: &CudaDevice, dims: [usize; 3]) -> Result<Level<R>, VoxelError> {
        let n = dims.iter().product();
        Ok(Level {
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
    }
}

/// The dims of a level as the kernels' 32-bit arguments.
fn dims32(dims: [usize; 3]) -> [u32; 3] {
    dims.map(|n| n as u32)
}

/// The wells' voxels on the device and their couplings to the nodes on the host.
struct Wells {
    /// The cell of the padded grid of each voxel any well reaches, each once, by voxel.
    cells: Buffer<u32>,
    /// A value per cell of `cells`, to and from the host.
    values: Buffer<f64>,
    /// The values of `values` on the host.
    host: Vec<f64>,
    /// The wells of each cell of `cells`: the node and the conductance, the wells in their order.
    rows: Rows,
    /// The position in `cells` of each voxel of each well, in the order of its voxels.
    positions: Vec<Vec<u32>>,
    /// A value per well.
    sums: Vec<f64>,
}

impl Wells {
    /// The wells of `problem` on `device`, `None` where it has none; `padded` the cells of the
    /// finest level along x and y.
    fn new(
        problem: &PerfusionProblem,
        device: &CudaDevice,
        padded: [usize; 3],
    ) -> Result<Option<Wells>, VoxelError> {
        if problem.wells.is_empty() {
            return Ok(None);
        }
        let mut voxels: Vec<u32> = (problem.wells.iter())
            .flat_map(|w| w.voxels.iter().copied())
            .collect();
        voxels.sort_unstable();
        voxels.dedup();
        let position = |v: u32| voxels.binary_search(&v).expect("a voxel of a well") as u32;
        let positions: Vec<Vec<u32>> = (problem.wells.iter())
            .map(|w| w.voxels.iter().map(|&v| position(v)).collect())
            .collect();
        let couplings = (problem.wells.iter().zip(&positions)).flat_map(|(well, positions)| {
            (positions.iter().zip(&well.g)).map(move |(&m, &g)| (m, well.node, g))
        });
        let rows = Rows::new(voxels.len(), couplings);
        let grid = &problem.grid;
        let limit = u64::from(u32::MAX) + 1;
        let count = padded.iter().map(|&n| n as u64).product::<u64>();
        if count > limit {
            // The kernels index the wells' cells with 32 bits.
            return Err(VoxelError::Capacity {
                what: "cells of the padded grid with wells",
                count,
                limit,
            });
        }
        let cells: Vec<u32> = (voxels.iter())
            .map(|&v| {
                let [i, j, k] = grid.ijk(v as usize);
                (i + padded[0] * (j + padded[1] * k)) as u32
            })
            .collect();
        let mut on_device = Buffer::zeros(device, cells.len())?;
        (device.stream().memcpy_htod(&cells, &mut on_device.slice))
            .map_err(|e| cuda_error("the wells' cells", e))?;
        Ok(Some(Wells {
            cells: on_device,
            values: Buffer::zeros(device, cells.len())?,
            host: vec![0.0; cells.len()],
            rows,
            positions,
            sums: vec![0.0; problem.wells.len()],
        }))
    }

    /// The number of cells, as the kernels' argument.
    fn count(&self) -> u32 {
        self.host.len() as u32
    }

    /// The wells' flows into each cell from the nodes at `x_n`, `sum g x_n`, into `values` on
    /// the host and the device.
    fn upload_from_nodes(&mut self, device: &CudaDevice, x_n: &[f64]) -> Result<(), VoxelError> {
        let rows = &self.rows;
        self.host.par_iter_mut().enumerate().for_each(|(m, w)| {
            let mut sum = 0.0;
            for &(node, g) in rows.row(m) {
                sum += g * x_n[node as usize];
            }
            *w = sum;
        });
        (device
            .stream()
            .memcpy_htod(&self.host, &mut self.values.slice))
        .map_err(|e| cuda_error("the wells' values to the device", e))
    }

    /// `values` from the device into `host`, waiting for them.
    fn download(&mut self, device: &CudaDevice) -> Result<(), VoxelError> {
        (device
            .stream()
            .memcpy_dtoh(&self.values.slice, &mut self.host))
        .map_err(|e| cuda_error("the wells' values from the device", e))?;
        device.synchronize()
    }

    /// Each well's flow `sum g x_t` into its node from the voxels' values `x_t` in `host`, into
    /// `sums`, each well's voxels in their order (as the CPU's `well_sums`).
    fn sums(&mut self, problem: &PerfusionProblem) {
        let host = &self.host;
        (self
            .sums
            .par_iter_mut()
            .zip(&problem.wells)
            .zip(&self.positions))
        .for_each(|((sum, well), positions)| {
            *sum = (positions.iter().zip(&well.g))
                .map(|(&m, &g)| g * host[m as usize])
                .sum();
        });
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
/// The operator times the search direction, and a staging area.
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
    /// The tissue block's diagonal and right-hand side on the host, for the flows.
    tissue: Tissue,
    /// The nodes' block.
    nodes: Nodes,
    /// The trees' exact solve.
    tree: TreeSolver,
    /// The multigrid's levels, the finest first.
    levels: Vec<Level<R>>,
    /// The operator's diagonal and faces in double, in single precision; in double the finest
    /// level's.
    op: Option<[Buffer<f64>; 4]>,
    /// The vectors' tissue parts, by slot.
    t: [Buffer<f64>; 6],
    /// The vectors' node parts, by slot.
    n: [Vec<f64>; 6],
    /// The wells.
    wells: Option<Wells>,
    /// The dot product's partial sums.
    partial: Buffer<f64>,
    /// The dot product.
    out: Buffer<f64>,
    /// The right-hand side and the solution of a tree solve, a value per node.
    rhs_n: Vec<f64>,
    /// The first tree solve's node values.
    first_n: Vec<f64>,
}

/// The steady perfusion of `problem` on `device` in `precision`, converged at a relative
/// residual and an imbalance of at most `rtol` ([`super::solve`]).
///
/// The device memory the solve needs ([`perfusion_bytes`]) is checked against the free memory
/// before anything is read or allocated.
///
/// Errors: [`VoxelError::Memory`] where the solve does not fit the device; [`VoxelError::Cuda`]
/// where the grid is too large for the kernels' launches or the driver or NVRTC fail; and the
/// errors of the CPU's solve.
pub(crate) fn solve(
    problem: &PerfusionProblem,
    device: &CudaDevice,
    precision: Precision,
    rtol: f64,
) -> Result<PerfusionSolution, VoxelError> {
    let wells = problem.wells.iter().map(|w| w.voxels.len()).sum();
    device.ensure_fits(perfusion_bytes(problem.grid.dims, wells, precision))?;
    check_launch_dims(level_dims(problem.grid.dims)[0])?;
    match precision {
        Precision::Single => Gpu::<f32>::new(problem, device)?.solve(rtol),
        Precision::Double => Gpu::<f64>::new(problem, device)?.solve(rtol),
    }
}

impl<'a, R: Real> Gpu<'a, R> {
    /// The system of `problem` on `device`: the levels built, the vectors at 0.
    fn new(problem: &'a PerfusionProblem, device: &'a CudaDevice) -> Result<Self, VoxelError> {
        let tree = TreeSolver::new(&problem.graph, &problem.wells, &problem.root_pa)?;
        let mut tissue = Tissue::new(problem, cpu::well_diagonal(problem));
        let nodes = Nodes::new(problem);
        let k = Kernels::load(device, R::PRECISION)?;
        let dims = problem.grid.dims;
        let all = level_dims(dims);
        let n0: usize = all[0].iter().product();
        let zeros = || Buffer::<f64>::zeros(device, n0);
        let t = [zeros()?, zeros()?, zeros()?, zeros()?, zeros()?, zeros()?];
        let levels = (all.iter())
            .map(|&d| Level::zeros(device, d))
            .collect::<Result<Vec<_>, _>>()?;
        let op = match R::PRECISION {
            Precision::Single => Some([zeros()?, zeros()?, zeros()?, zeros()?]),
            Precision::Double => None,
        };
        let wells = Wells::new(problem, device, all[0])?;
        let nodes_len = problem.graph.nodes.len();
        let mut gpu = Gpu {
            problem,
            device,
            k,
            tissue: Tissue {
                diag: Vec::new(),
                held: Vec::new(),
                well: Vec::new(),
                rhs: Vec::new(),
            },
            nodes,
            tree,
            levels,
            op,
            t,
            n: std::array::from_fn(|_| vec![0.0; nodes_len]),
            wells,
            partial: Buffer::zeros(device, DOT_BLOCKS)?,
            out: Buffer::zeros(device, 1)?,
            rhs_n: vec![0.0; nodes_len],
            first_n: vec![0.0; nodes_len],
        };
        gpu.build(&tissue)?;
        gpu.n[B].copy_from_slice(&gpu.nodes.rhs);
        // Only the multigrid's build reads the parts of the diagonal.
        tissue.held = Vec::new();
        tissue.well = Vec::new();
        gpu.tissue = tissue;
        Ok(gpu)
    }

    /// The finest level from the tissue block `tissue` and the faces of the problem, the
    /// coarser levels from it, the operator's arrays in single precision, and the right-hand
    /// side into slot `B`. The voxels' values pass through slot `Q`, left at 0.
    fn build(&mut self, tissue: &Tissue) -> Result<(), VoxelError> {
        let device = self.device;
        let k = &self.k;
        let [nx, ny, nz] = dims32(self.problem.grid.dims);
        let voxels = grid3(self.problem.grid.dims, false);
        let [px, py, pz] = dims32(self.levels[0].dims);
        let cells = grid3(self.levels[0].dims, false);

        stage(device, &mut self.t[Q], &tissue.diag)?;
        let (staged, level) = (&self.t[Q].slice, &mut self.levels[0]);
        launch!(
            device,
            k.pad_real,
            voxels,
            &nx,
            &ny,
            &nz,
            &px,
            &py,
            staged,
            &mut level.diag.slice
        )?;
        if let Some(op) = &mut self.op {
            launch!(
                device,
                k.pad,
                voxels,
                &nx,
                &ny,
                &nz,
                &px,
                &py,
                staged,
                &mut op[0].slice
            )?;
        }
        stage(device, &mut self.t[Q], &tissue.held)?;
        let (staged, level) = (&self.t[Q].slice, &mut self.levels[0]);
        launch!(
            device,
            k.pad_real,
            voxels,
            &nx,
            &ny,
            &nz,
            &px,
            &py,
            staged,
            &mut level.x.slice
        )?;
        if !tissue.well.is_empty() {
            stage(device, &mut self.t[Q], &tissue.well)?;
            let (staged, level) = (&self.t[Q].slice, &mut self.levels[0]);
            launch!(
                device,
                k.pad_real,
                voxels,
                &nx,
                &ny,
                &nz,
                &px,
                &py,
                staged,
                &mut level.b.slice
            )?;
        }
        for d in 0..3 {
            stage(device, &mut self.t[Q], &self.problem.face_g[d])?;
            let (staged, level) = (&self.t[Q].slice, &mut self.levels[0]);
            let face = &mut level.face[d].slice;
            launch!(
                device, k.pad_real, voxels, &nx, &ny, &nz, &px, &py, staged, &mut *face
            )?;
            let axis = d as u32;
            let diag = &level.diag.slice;
            launch!(
                device,
                k.mask_faces,
                cells,
                &px,
                &py,
                &pz,
                &axis,
                diag,
                face
            )?;
            if let Some(op) = &mut self.op {
                let [diag, faces @ ..] = op;
                let face = &mut faces[d].slice;
                launch!(
                    device, k.pad, voxels, &nx, &ny, &nz, &px, &py, staged, &mut *face
                )?;
                launch!(
                    device,
                    k.mask_faces_f64,
                    cells,
                    &px,
                    &py,
                    &pz,
                    &axis,
                    &diag.slice,
                    face
                )?;
            }
        }
        for l in 1..self.levels.len() {
            let (finer, coarser) = self.levels.split_at_mut(l);
            let (fine, coarse) = (&finer[l - 1], &mut coarser[0]);
            // The bead voxels are cells of the finest level, beside the free voxels; on the
            // coarser levels the held faces lie inside the cells and scale as the faces.
            let held_scale: f64 = if l == 1 { 1.0 } else { 0.5 };
            let [cx, cy, cz] = dims32(coarse.dims);
            let cfg = grid3(coarse.dims, false);
            let [c0, c1, c2] = &mut coarse.face;
            launch!(
                device,
                k.coarsen,
                cfg,
                &cx,
                &cy,
                &cz,
                &held_scale,
                &fine.face[0].slice,
                &fine.face[1].slice,
                &fine.face[2].slice,
                &fine.x.slice,
                &fine.b.slice,
                &mut c0.slice,
                &mut c1.slice,
                &mut c2.slice,
                &mut coarse.x.slice,
                &mut coarse.b.slice,
            )?;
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
                &coarse.x.slice,
                &coarse.b.slice,
                &mut coarse.diag.slice,
            )?;
        }
        for level in &mut self.levels {
            level.x.zero()?;
            level.b.zero()?;
        }
        stage(device, &mut self.t[Q], &tissue.rhs)?;
        let (staged, b) = two(&mut self.t, Q, B);
        launch!(
            device,
            k.pad,
            voxels,
            &nx,
            &ny,
            &nz,
            &px,
            &py,
            &staged.slice,
            &mut b.slice
        )?;
        self.t[Q].zero()
    }

    /// The dot product of the vectors in slots `a` and `b`: the tissue's part on the device,
    /// then the nodes' on the host.
    fn dot(&mut self, a: usize, b: usize) -> Result<f64, VoxelError> {
        let device = self.device;
        let n = self.t[a].slice.len() as u64;
        let first = LaunchConfig {
            grid_dim: (DOT_BLOCKS as u32, 1, 1),
            block_dim: (DOT_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ta, tb) = (&self.t[a].slice, &self.t[b].slice);
        launch!(
            device,
            self.k.dot_partial,
            first,
            &n,
            ta,
            tb,
            &mut self.partial.slice
        )?;
        let last = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (DOT_BLOCKS as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        launch!(
            device,
            self.k.dot_final,
            last,
            &self.partial.slice,
            &mut self.out.slice
        )?;
        let mut tissue = [0.0];
        (device.stream().memcpy_dtoh(&self.out.slice, &mut tissue))
            .map_err(|e| cuda_error("a dot product from the device", e))?;
        device.synchronize()?;
        Ok(tissue[0] + cpu::dot(&self.n[a], &self.n[b]))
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
            wells.upload_from_nodes(device, &self.n[x])?;
        }
        let [px, py, pz] = dims32(self.levels[0].dims);
        let cfg = grid3(self.levels[0].dims, false);
        let (tx, ty) = two(&mut self.t, x, y);
        let k = &self.k;
        match &self.op {
            Some([diag, f0, f1, f2]) => launch!(
                device,
                k.apply,
                cfg,
                &px,
                &py,
                &pz,
                &diag.slice,
                &f0.slice,
                &f1.slice,
                &f2.slice,
                &tx.slice,
                &mut ty.slice,
            )?,
            // In double the finest level's coefficients are the operator's.
            None => {
                let level = &self.levels[0];
                launch!(
                    device,
                    k.apply,
                    cfg,
                    &px,
                    &py,
                    &pz,
                    &level.diag.slice,
                    &level.face[0].slice,
                    &level.face[1].slice,
                    &level.face[2].slice,
                    &tx.slice,
                    &mut ty.slice,
                )?
            }
        }
        if let Some(wells) = &mut self.wells {
            let m = wells.count();
            let cfg = linear(m as usize, BLOCK);
            let (cells, values) = (&wells.cells.slice, &mut wells.values.slice);
            launch!(
                device,
                k.scatter_sub,
                cfg,
                &m,
                cells,
                &*values,
                &mut ty.slice
            )?;
            launch!(device, k.gather, cfg, &m, cells, &tx.slice, values)?;
            wells.download(device)?;
            wells.sums(self.problem);
        }
        let (nx, ny) = two(&mut self.n, x, y);
        self.nodes.apply(nx, ny);
        if let Some(wells) = &self.wells {
            for (well, sum) in self.problem.wells.iter().zip(&wells.sums) {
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
        let n0 = self.t[r].slice.len() as u64;
        let k = &self.k;
        let level = &mut self.levels[0];
        let (tr, tz) = two(&mut self.t, r, z);
        launch!(
            device,
            k.load_b,
            linear(n0 as usize, BLOCK),
            &n0,
            &tr.slice,
            &mut level.b.slice
        )?;
        if let Some(wells) = &mut self.wells {
            wells.upload_from_nodes(device, &self.first_n)?;
            let m = wells.count();
            let (cells, values) = (&wells.cells.slice, &wells.values.slice);
            let cfg = linear(m as usize, BLOCK);
            launch!(
                device,
                k.load_wells,
                cfg,
                &m,
                cells,
                &tr.slice,
                values,
                &mut level.b.slice
            )?;
        }
        level.x.zero()?;
        cycle(device, k, &mut self.levels)?;
        let level = &self.levels[0];
        let cfg = linear(n0 as usize, BLOCK);
        launch!(device, k.store_x, cfg, &n0, &level.x.slice, &mut tz.slice)?;
        if has_nodes {
            self.rhs_n.copy_from_slice(&self.n[r]);
            if let Some(wells) = &mut self.wells {
                let m = wells.count();
                let cfg = linear(m as usize, BLOCK);
                let (cells, values) = (&wells.cells.slice, &mut wells.values.slice);
                launch!(device, k.gather, cfg, &m, cells, &tz.slice, values)?;
                wells.download(device)?;
                wells.sums(self.problem);
                for (well, sum) in self.problem.wells.iter().zip(&wells.sums) {
                    self.rhs_n[well.node as usize] += sum;
                }
            }
            let (_, nz) = two(&mut self.n, r, z);
            self.tree.solve_in_place(&mut self.rhs_n, nz);
        }
        Ok(())
    }

    /// The pressures of slot `X` on the host, the voxels' in the grid's order. The tissue's
    /// part passes through slot `Q`.
    fn x_on_host(&mut self) -> Result<Pair, VoxelError> {
        let device = self.device;
        let [nx, ny, nz] = dims32(self.problem.grid.dims);
        let [px, py, _] = dims32(self.levels[0].dims);
        let cfg = grid3(self.problem.grid.dims, false);
        let (x, q) = two(&mut self.t, X, Q);
        launch!(
            device,
            self.k.unpad,
            cfg,
            &nx,
            &ny,
            &nz,
            &px,
            &py,
            &x.slice,
            &mut q.slice
        )?;
        let mut t = vec![0.0; self.problem.grid.len()];
        let head = self.t[Q].slice.slice(0..t.len());
        (device.stream().memcpy_dtoh(&head, &mut t))
            .map_err(|e| cuda_error("the pressures from the device", e))?;
        device.synchronize()?;
        Ok(Pair {
            t,
            n: self.n[X].clone(),
        })
    }

    /// The imbalance of the flows with the pressures of slot `X`, and those pressures on the
    /// host.
    fn imbalance(&mut self) -> Result<(f64, Pair), VoxelError> {
        let x = self.x_on_host()?;
        Ok((cpu::imbalance(self.problem, &self.tissue, &x), x))
    }

    /// The error of a conjugate gradient that `what` at a relative residual `residual`.
    fn failure(&mut self, what: String, residual: f64, rtol: f64) -> VoxelError {
        match self.imbalance() {
            Ok((imbalance, _)) => VoxelError::Solver(format!(
                "the perfusion's conjugate gradient on the GPU {what}: relative residual \
                 {residual:e}, imbalance {imbalance:e}, tolerance {rtol:e}"
            )),
            Err(e) => e,
        }
    }

    /// The conjugate gradient of the CPU's solve ([`cpu::solve`]) on the device.
    fn solve(mut self, rtol: f64) -> Result<PerfusionSolution, VoxelError> {
        let b_norm = self.dot(B, B)?.sqrt();
        let mut iterations = 0;
        let mut residual = 0.0;
        // The pressures on the host where the solve stops on them.
        let mut converged = None;
        if b_norm > 0.0 {
            let (mut r, mut z) = (R0, Z0);
            self.copy(B, r)?;
            self.precondition(r, z)?;
            self.copy(z, P)?;
            let mut rz = self.dot(r, z)?;
            // The true relative residual at the start of the current window.
            let mut window_start = 1.0;
            loop {
                iterations += 1;
                self.apply(P, Q)?;
                let pq = self.dot(P, Q)?;
                if !(pq > 0.0 && pq.is_finite()) {
                    let what = format!("broke down at iteration {iterations} (p A p = {pq:e})");
                    let residual = self.dot(r, r)?.sqrt() / b_norm;
                    return Err(self.failure(what, residual, rtol));
                }
                let alpha = rz / pq;
                self.add_scaled(alpha, P, X)?;
                self.add_scaled(-alpha, Q, r)?;
                let window_end = iterations % STAGNATION_WINDOW == 0;
                if self.dot(r, r)?.sqrt() <= rtol * b_norm || window_end {
                    // The true residual into `z`, then it replaces the recurrence's.
                    self.apply(X, Q)?;
                    self.copy(B, z)?;
                    self.add_scaled(-1.0, Q, z)?;
                    std::mem::swap(&mut r, &mut z);
                    residual = self.dot(r, r)?.sqrt() / b_norm;
                    if residual <= rtol {
                        let (imbalance, x) = self.imbalance()?;
                        if imbalance <= rtol {
                            converged = Some(x);
                            break;
                        }
                    }
                    if window_end {
                        if residual > STAGNATION_FACTOR * window_start {
                            let what = format!(
                                "stagnated at iteration {iterations}: the residual fell from \
                                 {window_start:e} by less than a factor {STAGNATION_FACTOR} \
                                 over {STAGNATION_WINDOW} iterations"
                            );
                            return Err(self.failure(what, residual, rtol));
                        }
                        window_start = residual;
                    }
                }
                if iterations == MAX_ITERATIONS {
                    let what = format!("did not converge in {MAX_ITERATIONS} iterations");
                    let residual = self.dot(r, r)?.sqrt() / b_norm;
                    return Err(self.failure(what, residual, rtol));
                }
                self.precondition(r, z)?;
                let rz_next = self.dot(r, z)?;
                self.scale_and_add(rz_next / rz, z, P)?;
                rz = rz_next;
            }
        }
        let x = match converged {
            Some(x) => x,
            None => self.x_on_host()?,
        };
        Ok(cpu::solution(
            self.problem,
            &self.tissue,
            x,
            iterations,
            residual,
        ))
    }
}

/// `values` (a value per voxel of the grid) into the first values of `staging` on `device`.
fn stage(device: &CudaDevice, staging: &mut Buffer<f64>, values: &[f64]) -> Result<(), VoxelError> {
    let mut head = staging.slice.slice_mut(0..values.len());
    (device.stream().memcpy_htod(values, &mut head))
        .map_err(|e| cuda_error("the problem's values to the device", e))
}

/// A red-black half sweep of colour `colour` on `level`.
fn half_sweep<R: Real>(
    device: &CudaDevice,
    k: &Kernels,
    level: &mut Level<R>,
    colour: u32,
) -> Result<(), VoxelError> {
    let [nx, ny, nz] = dims32(level.dims);
    let cfg = grid3(level.dims, true);
    launch!(
        device,
        k.half_sweep,
        cfg,
        &nx,
        &ny,
        &nz,
        &colour,
        &level.diag.slice,
        &level.face[0].slice,
        &level.face[1].slice,
        &level.face[2].slice,
        &level.b.slice,
        &mut level.x.slice,
    )
}

/// The V-cycle of the first of `levels` on its right-hand side from its iterate, the coarser
/// levels below it: the CPU's ([`super::multigrid::Multigrid`]).
fn cycle<R: Real>(
    device: &CudaDevice,
    k: &Kernels,
    levels: &mut [Level<R>],
) -> Result<(), VoxelError> {
    let (level, coarser) = levels.split_first_mut().expect("a level");
    let [nx, ny, nz] = dims32(level.dims);
    let Some(coarse) = coarser.first_mut() else {
        let half_sweeps = COARSEST_HALF_SWEEPS as u32;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (COARSEST_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        return launch!(
            device,
            k.coarsest,
            cfg,
            &nx,
            &ny,
            &nz,
            &half_sweeps,
            &level.diag.slice,
            &level.face[0].slice,
            &level.face[1].slice,
            &level.face[2].slice,
            &level.b.slice,
            &mut level.x.slice,
        );
    };
    for _ in 0..SMOOTHING_SWEEPS {
        half_sweep(device, k, level, 0)?;
        half_sweep(device, k, level, 1)?;
    }
    let [cx, cy, cz] = dims32(coarse.dims);
    launch!(
        device,
        k.residual_restrict,
        grid3(coarse.dims, false),
        &cx,
        &cy,
        &cz,
        &level.diag.slice,
        &level.face[0].slice,
        &level.face[1].slice,
        &level.face[2].slice,
        &level.b.slice,
        &level.x.slice,
        &mut coarse.b.slice,
    )?;
    coarse.x.zero()?;
    cycle(device, k, coarser)?;
    let coarse = &coarser[0];
    launch!(
        device,
        k.prolong,
        grid3(level.dims, false),
        &nx,
        &ny,
        &nz,
        &cx,
        &cy,
        &level.diag.slice,
        &coarse.x.slice,
        &mut level.x.slice,
    )?;
    for _ in 0..SMOOTHING_SWEEPS {
        half_sweep(device, k, level, 1)?;
        half_sweep(device, k, level, 0)?;
    }
    Ok(())
}
