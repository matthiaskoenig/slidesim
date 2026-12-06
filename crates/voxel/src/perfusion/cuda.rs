//! The perfusion solve on a CUDA device: the CPU's preconditioned conjugate gradient
//! ([`super::cpu`]), its tissue vectors on the device.
//!
//! The conjugate gradient runs in double: its vectors over the tissue are on the device, a value
//! per voxel of the grid, as are the operator's diagonal and faces; its vectors over the trees'
//! nodes are on the host, as is the exact tree solve. Each operator application and each
//! preconditioner application moves only a value per well between them: the wells' links are
//! found on the device from the balls (`kernels/wells.cu`), the flows into a voxel from its wells'
//! nodes and each well's sum over its voxels with the CPU's bits. The
//! preconditioner's V-cycle runs in the precision's `REAL` with the CPU's rules
//! (`kernels/multigrid.cu`): the finest level's smoother and residual read the operator's double
//! coefficients ([`Coeffs::Fine`]), held once on the device in either precision, the coarse
//! levels their own in `REAL` ([`Coeffs::Coarse`]). In single precision the outer conjugate
//! gradient, whose operator is that of the double precision problem, refines the V-cycle's
//! result to the double precision tolerance.
//!
//! Every reduction on the device has a fixed shape (`kernels/vector.cu`) and every other kernel
//! writes each value from the same reads, so the solve is the same bit for bit on every run of
//! the same build on the same device; the host's parts run as on the CPU.

use std::time::Instant;

use contracts::Precision;
use cudarc::driver::{
    CudaFunction, DevicePtr, DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits,
};
use rayon::prelude::*;

use super::balance::{self, BeadFaces};
use super::cpu::{
    self, Convergence, MAX_ITERATIONS, Nodes, Pair, STAGNATION_FACTOR, STAGNATION_WINDOW,
};
use super::multigrid::{COARSEST_HALF_SWEEPS, SMOOTHING_SWEEPS, level_dims};
use super::tree::TreeSolver;
use super::{PerfusionSolution, Tissue, Tolerances};
use crate::cuda::memory::{
    Buffer, PERFUSION_PART, Released, device_perfusion_bytes, perfusion_bytes,
};
use crate::cuda::wells::{DeviceWells, wells_source};
use crate::cuda::{
    COARSEST_THREADS, CudaDevice, DOT_BLOCKS, DOT_THREADS, Real, check_launch_dims, cuda_error,
    grid3, linear,
};
use crate::{PerfusionProblem, VoxelError};

/// The source of the conjugate gradient's double precision vectors and operator.
const VECTOR: &str = include_str!("../../kernels/vector.cu");

/// The source of the multigrid, compiled per precision.
const MULTIGRID: &str = include_str!("../../kernels/multigrid.cu");

/// The threads of a block of the kernels over a vector.
const BLOCK: u32 = 256;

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
    /// The dot product's first pass.
    dot_partial: CudaFunction,
    /// The dot product's second pass, and the sum's.
    dot_final: CudaFunction,
    /// The sum's first pass.
    sum_partial: CudaFunction,
    /// The magnitudes of the tissue's rows of the residual.
    magnitude_rows: CudaFunction,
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
        let vector = device.module("vector", VECTOR, Precision::Double, &[])?;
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
            dot_partial: vector.function("dot_partial")?,
            dot_final: vector.function("dot_final")?,
            sum_partial: vector.function("sum_partial")?,
            magnitude_rows: vector.function("magnitude_rows")?,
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

/// The threads of a block of the wells' sums, a thread per ball: few, so the balls spread over
/// the device's multiprocessors.
const BALL_THREADS: u32 = 32;

/// The wells on the device ([`DeviceWells`]) with the voxels' tissue fractions their links'
/// conductances follow from, and a value per well to and from the host: the links are found by
/// the kernels of `kernels/wells.cu`, none stored.
struct Wells {
    /// The balls, their rows and bins.
    device: DeviceWells,
    /// The tissue fraction of each voxel.
    tissue: Buffer<f32>,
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
}

impl Wells {
    /// The wells of `problem` on `device` with their kernels in `precision`, `None` where it has
    /// none.
    fn new(
        problem: &PerfusionProblem,
        device: &CudaDevice,
        precision: Precision,
    ) -> Result<Option<Wells>, VoxelError> {
        let Some(on_device) = DeviceWells::new(device, &problem.wells)? else {
            return Ok(None);
        };
        let source = format!("{}\n{WELLS_KERNELS}", wells_source());
        let module = device.module("wells", &source, precision, &["--fmad=false"])?;
        let n = problem.wells.len();
        Ok(Some(Wells {
            device: on_device,
            tissue: Buffer::from_host(device, &problem.fractions.tissue)?,
            node: Buffer::zeros(device, n)?,
            sums: Buffer::zeros(device, n)?,
            host_node: vec![0.0; n],
            host_sums: vec![0.0; n],
            to_voxels: module.function("to_voxels")?,
            ball_sums: module.function("ball_sums")?,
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
        launch!(
            device,
            self.to_voxels,
            grid3(dims, false),
            &nx,
            &ny,
            &nz,
            &arg,
            &self.tissue.slice,
            &self.node.slice,
            &load,
            &r,
            &y,
            &b
        )
    }

    /// Each well's sum over its links of the voxels' values at the device address `x` into
    /// `host_sums`, waiting for them: `sum g x_t`, or with `magnitude` `sum g (|x_n| + |x_t|)`
    /// with the nodes' absolute values uploaded ([`Wells::upload_nodes`]).
    fn sums(&mut self, device: &CudaDevice, x: u64, magnitude: bool) -> Result<(), VoxelError> {
        let arg = self.device.arg(device.stream());
        let magnitude = u32::from(magnitude);
        let cfg = linear(self.host_sums.len(), BALL_THREADS);
        launch!(
            device,
            self.ball_sums,
            cfg,
            &arg,
            &self.tissue.slice,
            &x,
            &self.node.slice,
            &magnitude,
            &mut self.sums.slice
        )?;
        (device
            .stream()
            .memcpy_dtoh(&self.sums.slice, &mut self.host_sums))
        .map_err(|e| cuda_error("the wells' sums from the device", e))?;
        device.synchronize()
    }
}

/// The device address of `buffer`'s values.
fn address<T>(buffer: &Buffer<T>, device: &CudaDevice) -> u64 {
    // The context does not track the streams' events (`CudaDevice::open`): the address alone.
    buffer.slice.device_ptr(device.stream()).0
}

/// The free voxels beside the beads' faces on the device, whose pressures the imbalance reads:
/// gathered there and downloaded alone.
struct Gathered {
    /// The voxels' linear indices, those of [`BeadFaces::voxels`].
    cells: Buffer<u32>,
    /// A pressure per cell of `cells`.
    values: Buffer<f64>,
    /// The values of `values` on the host.
    host: Vec<f64>,
}

impl Gathered {
    /// The voxels `voxels` on `device`, `None` where there are none.
    fn new(device: &CudaDevice, voxels: &[u32]) -> Result<Option<Gathered>, VoxelError> {
        if voxels.is_empty() {
            return Ok(None);
        }
        let mut cells = Buffer::zeros(device, voxels.len())?;
        (device.stream().memcpy_htod(voxels, &mut cells.slice))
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
    /// The tissue block's diagonal and right-hand side on the host, for the flows.
    tissue: Tissue,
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
    /// The free voxels of `faces` on the device.
    gathered: Option<Gathered>,
    /// The dot product's partial sums.
    partial: Buffer<f64>,
    /// The dot product.
    out: Buffer<f64>,
    /// The right-hand side and the solution of a tree solve, a value per node.
    rhs_n: Vec<f64>,
    /// The first tree solve's node values.
    first_n: Vec<f64>,
}

/// The steady perfusion of `problem` on `device` in `precision`, converged at the residual and
/// imbalance of `tolerances` ([`super::solve_with`]).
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
    tolerances: &Tolerances,
) -> Result<PerfusionSolution, VoxelError> {
    let faces = BeadFaces::new(problem)?;
    let beads = faces.voxels.len();
    device.ensure_fits(
        PERFUSION_PART,
        perfusion_bytes(problem.grid.dims, &problem.wells.sizes(), beads, precision),
    )?;
    check_launch_dims(problem.grid.dims)?;
    let start = Instant::now();
    let solution = match precision {
        Precision::Single => {
            Gpu::<f32>::new(problem, device, faces).and_then(|gpu| gpu.solve(tolerances))
        }
        Precision::Double => {
            Gpu::<f64>::new(problem, device, faces).and_then(|gpu| gpu.solve(tolerances))
        }
    };
    // The buffers are freed into the driver's stream-ordered pool, which gives the memory back to
    // the device at the next synchronization: now, so the memory is free again once the solve
    // returns.
    let freed = device.synchronize();
    let solution = solution?;
    freed?;
    log::debug!(
        "perfusion on the GPU in {precision:?}: {:.3} s in all",
        start.elapsed().as_secs_f64()
    );
    Ok(solution)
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
    /// voxels' pressures and the problem's face conductances, for a transport in double
    /// precision ([`DevicePerfusion::with_precision`]).
    ///
    /// Errors: [`VoxelError::Contract`] for a solution that is not that of `problem` and a
    /// problem without its conductances (a run drops them after the solve);
    /// [`VoxelError::Cuda`] where an allocation or a copy fails.
    pub fn upload(
        problem: &PerfusionProblem,
        solution: &PerfusionSolution,
        device: &CudaDevice,
    ) -> Result<DevicePerfusion, VoxelError> {
        let voxels = problem.grid.len();
        let graph = &problem.graph;
        let alike = solution.tissue_pa.len() == voxels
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
        let pressure = Buffer::from_host(device, &solution.tissue_pa)?;
        let conductance = [
            Buffer::from_host(device, &problem.face_g[0])?,
            Buffer::from_host(device, &problem.face_g[1])?,
            Buffer::from_host(device, &problem.face_g[2])?,
        ];
        device.synchronize()?;
        Ok(DevicePerfusion {
            precision: Precision::Double,
            voxels,
            pressure,
            conductance,
            node_pa: solution.node_pa.clone(),
            edge_flow: solution.edge_flow.clone(),
            root_flow: solution.root_flow.clone(),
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

/// The steady perfusion of `problem` on `device` in `precision` ([`solve`]), then its voxels'
/// pressures and the problem's face conductances copied to the device once the solve's buffers
/// are freed ([`DevicePerfusion::upload`]): the pressures are the host's (the bead voxels at
/// their beads' pressures, NaN where no unknown), and the solve's operator holds the
/// conductances masked to its unknowns, so neither is a buffer of the solve.
///
/// Errors: those of [`solve`] and of [`DevicePerfusion::upload`].
pub(crate) fn solve_on_device(
    problem: &PerfusionProblem,
    device: &CudaDevice,
    precision: Precision,
    tolerances: &Tolerances,
) -> Result<(PerfusionSolution, DevicePerfusion), VoxelError> {
    let solution = solve(problem, device, precision, tolerances)?;
    let on_device = DevicePerfusion::upload(problem, &solution, device)?.with_precision(precision);
    Ok((solution, on_device))
}

/// `values` into `buffer` on `device`, as long as each other.
fn upload(device: &CudaDevice, values: &[f64], buffer: &mut Buffer<f64>) -> Result<(), VoxelError> {
    (device.stream().memcpy_htod(values, &mut buffer.slice))
        .map_err(|e| cuda_error("the problem's values to the device", e))
}

impl<'a, R: Real> Gpu<'a, R> {
    /// The system of `problem` on `device`: the levels built, the vectors at 0.
    fn new(
        problem: &'a PerfusionProblem,
        device: &'a CudaDevice,
        faces: BeadFaces,
    ) -> Result<Self, VoxelError> {
        let start = Instant::now();
        let tree = TreeSolver::new(&problem.graph, &cpu::held(problem), &problem.root_pa)?;
        let mut tissue = Tissue::new(problem, cpu::well_diagonal(problem));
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
        let wells = Wells::new(problem, device, R::PRECISION)?;
        let gathered = Gathered::new(device, &faces.voxels)?;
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
            op,
            levels,
            coarse,
            t,
            n: std::array::from_fn(|_| vec![0.0; nodes_len]),
            wells,
            faces,
            gathered,
            partial: Buffer::zeros(device, DOT_BLOCKS as usize)?,
            out: Buffer::zeros(device, 1)?,
            rhs_n: vec![0.0; nodes_len],
            first_n: vec![0.0; nodes_len],
        };
        gpu.build(&tissue)?;
        gpu.n[B].copy_from_slice(&gpu.nodes.rhs);
        // The solve holds all its buffers now: what the driver has left.
        device.synchronize()?;
        device.note_free_memory()?;
        // Only the multigrid's build reads the parts of the diagonal.
        tissue.held = Vec::new();
        tissue.well = Vec::new();
        gpu.tissue = tissue;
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

    /// The dot product of the vectors in slots `a` and `b`: the tissue's part on the device,
    /// then the nodes' on the host.
    fn dot(&mut self, a: usize, b: usize) -> Result<f64, VoxelError> {
        let device = self.device;
        let n = self.t[a].slice.len() as u64;
        let first = LaunchConfig {
            grid_dim: (DOT_BLOCKS, 1, 1),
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
            block_dim: (DOT_BLOCKS, 1, 1),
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
            wells.sums(device, address(tx, device), false)?;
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
                wells.sums(device, address(tz, device), false)?;
                for (well, sum) in self.problem.wells.wells().iter().zip(&wells.host_sums) {
                    self.rhs_n[well.node as usize] += sum;
                }
            }
            let (_, nz) = two(&mut self.n, r, z);
            self.tree.solve_in_place(&mut self.rhs_n, nz);
        }
        Ok(())
    }

    /// The pressures of slot `X` on the host, the voxels' in the grid's order.
    fn x_on_host(&mut self) -> Result<Pair, VoxelError> {
        let mut t = vec![0.0; self.problem.grid.len()];
        (self.device.stream().memcpy_dtoh(&self.t[X].slice, &mut t))
            .map_err(|e| cuda_error("the pressures from the device", e))?;
        self.device.synchronize()?;
        Ok(Pair {
            t,
            n: self.n[X].clone(),
        })
    }

    /// The sum of the values of slot `a`, of the dot product's fixed shape.
    fn sum(&mut self, a: usize) -> Result<f64, VoxelError> {
        let device = self.device;
        let n = self.t[a].slice.len() as u64;
        let first = LaunchConfig {
            grid_dim: (DOT_BLOCKS, 1, 1),
            block_dim: (DOT_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        launch!(
            device,
            self.k.sum_partial,
            first,
            &n,
            &self.t[a].slice,
            &mut self.partial.slice
        )?;
        let last = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (DOT_BLOCKS, 1, 1),
            shared_mem_bytes: 0,
        };
        launch!(
            device,
            self.k.dot_final,
            last,
            &self.partial.slice,
            &mut self.out.slice
        )?;
        let mut sum = [0.0];
        (device.stream().memcpy_dtoh(&self.out.slice, &mut sum))
            .map_err(|e| cuda_error("a sum from the device", e))?;
        device.synchronize()?;
        Ok(sum[0])
    }

    /// `S = sum_i (|A| |x| + |b|)_i` over the unknowns at the pressures of slot `X`
    /// ([`super::Tolerances`]): the tissue's rows on the device into slot `Q` (which the next
    /// operator application rewrites) and summed there, the nodes' rows and the wells'
    /// couplings on the host, as on the CPU.
    fn magnitude(&mut self) -> Result<f64, VoxelError> {
        let device = self.device;
        let dims = self.problem.grid.dims;
        let [nx, ny, nz] = dims32(dims);
        let op = &self.op;
        let [tx, tb, tq] = self.t.get_disjoint_mut([X, B, Q]).expect("distinct slots");
        launch!(
            device,
            self.k.magnitude_rows,
            grid3(dims, false),
            &nx,
            &ny,
            &nz,
            &op.diag.slice,
            &op.face[0].slice,
            &op.face[1].slice,
            &op.face[2].slice,
            &tx.slice,
            &tb.slice,
            &mut tq.slice,
        )?;
        let tissue = self.sum(Q)?;
        let nodes = self.nodes.magnitude(&self.n[X], &self.n[B]);
        let wells = match &mut self.wells {
            Some(wells) => {
                wells.upload_nodes(device, self.problem, &self.n[X], true)?;
                wells.sums(device, address(&self.t[X], device), true)?;
                let mut sum = 0.0;
                for s in &wells.host_sums {
                    sum += s;
                }
                sum
            }
            None => 0.0,
        };
        Ok(tissue + nodes + wells)
    }

    /// The imbalance of the flows with the pressures of slot `X` and its tolerance of
    /// `tolerances`: the pressures of the bead faces' voxels gathered on the device and
    /// downloaded alone, the magnitudes `S` summed on the device ([`Gpu::magnitude`]).
    fn imbalance(&mut self, tolerances: &Tolerances) -> Result<(f64, f64), VoxelError> {
        let pressures = match &mut self.gathered {
            Some(gathered) => gathered.gather(self.device, &self.k, &self.t[X])?,
            None => &[],
        };
        let balance = balance::balance(self.problem, &self.faces, &self.n[X], pressures);
        let magnitude = self.magnitude()?;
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
    /// gathered on the device ([`Gathered`]). From then on every iteration checks both, for at
    /// most [`cpu::IMBALANCE_ITERATIONS`] more ([`Convergence`]), the recurrence's residual
    /// replaced only at the end of a window. The pressures of every voxel are downloaded once,
    /// for the solution.
    fn solve(mut self, tolerances: &Tolerances) -> Result<PerfusionSolution, VoxelError> {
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
                    // Past the residual's convergence the imbalance's iterations bound the
                    // solve.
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
        let x = self.x_on_host()?;
        let downloaded = Instant::now();
        let solution = cpu::solution(
            self.problem,
            &self.tissue,
            &self.faces,
            x,
            iterations,
            residual,
            imbalance_tolerance,
        );
        log::debug!(
            "perfusion on the GPU: {iterations} iterations in {:.3} s, the pressures downloaded \
             in {:.3} s, the solution on the host in {:.3} s",
            (solved - start).as_secs_f64(),
            (downloaded - solved).as_secs_f64(),
            downloaded.elapsed().as_secs_f64()
        );
        Ok(solution)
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
