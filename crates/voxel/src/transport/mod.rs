//! The transport of a field by the flow of its phase: conservative implicit finite volumes
//! through the tissue's share of the phase (a concentration per free voxel) and the lumen of the
//! phase's trees (one per vessel node), with the phase's steady flows: the blood's perfusion
//! through A, P and V, or the bile's flow through B ([`TransportPlan::new`]).
//!
//! The scheme is first-order upwind backward Euler in flux form over the faces of each cell `c`
//! with its storage `S_c` ([`TransportPlan`]), split per step into the advection and the diffusion.
//! The advection `S_c (u_c' - u_c) = dt sum_in Q_f u_up' - dt q_out u_c'` with `q_out = sum_in Q_f
//! + Q_c`, the blood entering at a boundary at its inflow concentration at the step's end, is
//! solved exactly by one sweep; the diffusion `S_c (u_c'' - u_c') = dt sum_f D_f (w_f - u_c'')`
//! over the tissue cells after it by the conjugate gradient ([`Diffusion`]). The cell's volume
//! source `Q_c` ([`TransportPlan::source`], 0 without one) is agent-free water its out-flows carry
//! beyond its in-flows: the bile's secretion, which dilutes it, or the blood's loss of that water,
//! which concentrates it. Each face's flux is taken from one cell and added to the other, so the
//! amount changes only through the boundary. The advection is implicit and solved exactly by one
//! sweep over the wavefronts of the plan's order ([`SweepOrder`]), each cell after the cells upwind
//! of it: it takes any step, and so does the implicit diffusion, whose two-point fluxes keep every
//! concentration at least 0 and, without sources, within the range of the initial and the inflow
//! values. Only a sink its cell's in-flow cannot carry bounds the step
//! ([`TransportPlan::with_step`]).
//!
//! The perfusion's flows carry the source per cell only to its residual: a cell's net outflow
//! less its source, its continuity residual `d_c` ([`TransportPlan::continuity`]), is small but
//! not 0, and in flux form a constant field would drift by `u d_c / S_c`. As finite volume codes
//! do with an imperfectly continuous flux field (OpenFOAM's `- Sp(div(phi), T)`), the scheme
//! compensates it: the cell drops its continuity residual's term at its new value, a constant
//! field stays constant to rounding, and the amount changes through the boundary and by the
//! compensation's integral, which the transport accounts for ([`BoundaryTotals::continuity`]).
//!
//! The CPU runs the sweep in double precision, the reference. A CUDA device runs it a launch per
//! wavefront, the launches of a step captured once into a CUDA graph, its concentrations in
//! `float` or `double`: in double the CPU's bits, the amounts, the boundary's inflow and outflow
//! and the compensation's amount summed in double in a fixed order; in single its values within
//! 1e-5 of them, computed in `float` alone, and each cell's amount in i64 fixed point, so every
//! sum of amounts is an integer and the balance closes exactly ([`Transport::fixed_balance`]).
//!
//! On the CPU the plan is built on the host ([`TransportPlan`]), per field. On a CUDA device the
//! plan's flows, the order of its sweep and its rows are built on the device once, from the
//! perfusion's pressures and conductances left there ([`DeviceFlows`]), and shared by the
//! fields; each field's storages and diffusive conductances are computed on the device too
//! ([`Transport::on_device`]). Its flows, its order and its residuals are the host plan's bits.
//!
//! At an output time the levels of the field's multiscale image ([`Transport::field_levels`]) are
//! made on the CPU from its concentrations, or on a CUDA device by a kernel queued after the
//! step, the host's bits, and copied to page-locked host memory on a stream of their own while
//! the sweep steps on.

pub(crate) mod device_plan;
pub mod diffusion;
pub(crate) mod diffusion_gpu;
pub(crate) mod gpu;
pub mod order;
pub(crate) mod parts;
pub(crate) mod pass_loop;
pub(crate) mod plan;
pub(crate) mod pyramid;
pub(crate) mod sweep;

/// The sums of the in-flows into a ball's node from one of its wells and of their terms `q u'`
/// per 32 rows of the well's box, by (well, chunk) ascending: `[q, q u']` each
/// ([`crate::testing::sweep_ball_chunks`]).
pub type BallChunkSums = Vec<((u32, u32), [f64; 2])>;
mod wells;

use std::sync::Arc;

use contracts::{ContractError, FieldSpec, Precision, VoxelOptions};
use rayon::ThreadPool;
use rayon::prelude::*;

use crate::cuda::download::Download;
use crate::fractions::tissue_of;
use crate::partition::Partition;
use crate::store::multiscale;
use crate::{PerfusionProblem, VoxelError};

pub use device_plan::{DeviceFlows, FlowsView, Upwind, check_sizes};
pub use diffusion::{
    DIFFUSION_MAX_ITERATIONS, DIFFUSION_RESIDUAL_FLOOR, DiffusedStep, Diffusion, DiffusionStats,
    DiffusionTally, KAPPA_VCYCLE, Preconditioner, diffusing_of, full_voxel_kappa,
};
pub use order::{OrderTimes, SweepOrder, TreesApart};
pub use plan::{Boundary, InflowTable, PlanSizes, TransportPlan};

use device_plan::FlowsIn;
use diffusion::DiffusionSteps;
use plan::{NONE, TissueCoefficients};

/// The amounts of the field in the two compartments its phase carries it in, in mM um^3.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Amounts {
    /// In the tissue's share of the field's phase, the sinusoidal blood or the bile: `sum S_c
    /// u_c` over the tissue cells.
    pub tissue: f64,
    /// In the lumen of the trees: `sum S_n u_n` over the vessel nodes.
    pub lumen: f64,
}

/// The sums of a transport's sweep per part, before they are combined in the fixed tree
/// ([`crate::reduce`]): the parts are the bricks of the grid (their tissue cells), then the chunks
/// of 4096 nodes. For the tests, which compare a device's parts with the CPU's bit for bit.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq)]
pub struct SumParts {
    /// The amount `sum S u` of each part at the current state.
    pub amounts: Vec<crate::reduce::Neumaier>,
    /// The compensation's amount of each part since time 0.
    pub continuity: Vec<crate::reduce::Neumaier>,
}

/// The amounts of the field that crossed each boundary since time 0, in mM um^3, in the order of
/// [`TransportPlan::boundaries`] (per held tag, then per root), and the amount the compensation
/// of the continuity residual added: the balance `amount(t) - amount(0) - inflow + outflow -
/// continuity` closes to rounding.
#[derive(Debug, Clone, PartialEq)]
pub struct BoundaryTotals {
    /// The amount that entered through each boundary.
    pub inflow: Vec<f64>,
    /// The amount that left through each boundary.
    pub outflow: Vec<f64>,
    /// The amount the compensation `u_c d_c` added over all cells (negative where it removed),
    /// at most `t max_c |d_c| / S_c` ([`TransportPlan::continuity_rate`]) of the amount.
    pub continuity: f64,
}

/// The output times whose levels may wait to be read at once ([`Transport::field_levels`]): on a
/// CUDA device the page-locked host buffers their copies go to, each held until its levels are
/// read ([`PendingLevels::wait`]); the writer of a run's store holds at most as many outputs
/// unwritten ([`crate::run::output::Writer`]).
pub const PINNED_BUFFERS: usize = 2;

/// The levels of a field's multiscale image at an output time from a level on
/// ([`Transport::field_levels`]): made on the CPU, or made on a CUDA device up to the alignment
/// and on their way to the host, the coarser ones made there once they have come.
pub struct PendingLevels {
    /// The first level.
    first: usize,
    /// The levels or their copy.
    levels: Pending,
}

/// The levels of [`PendingLevels`] or their copy.
enum Pending {
    /// Made on the host.
    Ready(Vec<Vec<f32>>),
    /// Copied from the device, where they lie in its host buffer as `layout` says.
    Copied {
        /// The copy.
        download: Download,
        /// Where the levels lie in its host buffer.
        layout: pyramid::Layout,
    },
}

impl PendingLevels {
    /// The levels `levels` from `first` on, made on the host.
    pub fn ready(first: usize, levels: Vec<Vec<f32>>) -> PendingLevels {
        PendingLevels {
            first,
            levels: Pending::Ready(levels),
        }
    }

    /// The levels from `first` on, on their way to the host by `download`, lying in its host
    /// buffer as `layout` says.
    pub(crate) fn copied(
        first: usize,
        download: Download,
        layout: pyramid::Layout,
    ) -> PendingLevels {
        PendingLevels {
            first,
            levels: Pending::Copied { download, layout },
        }
    }

    /// The first level.
    pub fn first(&self) -> usize {
        self.first
    }

    /// The levels from [`PendingLevels::first`] on, finest first, each a value per voxel of its
    /// level in the order of [`crate::Grid::index`] over its dims; from a CUDA device once their
    /// copy has run, read from its host buffer on the threads of the rayon pool this is called
    /// in (the levels past [`crate::partition::ALIGN_LEVELS`] made there from its means and
    /// weights, [`multiscale::levels_past`]), the buffer then free for the next.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy, or the device's work before it, failed.
    pub fn wait(self) -> Result<Vec<Vec<f32>>, VoxelError> {
        match self.levels {
            Pending::Ready(levels) => Ok(levels),
            Pending::Copied { download, layout } => download.read(|values| layout.read(values)),
        }
    }
}

/// The passes of the steps of a transport so far ([`Transport::passes`]): those of a sweep cut
/// into the parts of a partition ([`Transport::on_parts`]), each 0 before its first step; 1 each
/// of a sweep of the whole grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PassStats {
    /// The fewest passes of a step.
    pub min: u32,
    /// The mean passes of a step.
    pub mean: f64,
    /// The most passes of a step.
    pub max: u32,
}

/// The state of a sweep on the CPU: of the whole grid, or cut into the parts of a partition.
#[derive(Debug)]
enum CpuState {
    /// The sweep of the whole grid.
    Whole(Box<sweep::Sweep>),
    /// The sweep cut into parts, one rank per card.
    Parts(Box<parts::Parts>),
}

impl CpuState {
    /// The concentration of each cell in mM, in the order of [`Transport::state`].
    fn u(&self) -> &[f64] {
        match self {
            CpuState::Whole(sweep) => &sweep.u,
            CpuState::Parts(parts) => &parts.u,
        }
    }

    /// The concentrations to set, in the order of [`Transport::state`]: cut into parts, they reach
    /// the parts before the next step.
    fn u_mut(&mut self) -> &mut [f64] {
        match self {
            CpuState::Whole(sweep) => &mut sweep.u,
            CpuState::Parts(parts) => parts.values_mut(),
        }
    }

    /// One step of `plan` of `h` s from `t` on the threads of `pool`: the sweep, then the
    /// diffusion `diffusion` (none where the field does not diffuse) on the whole grid, the
    /// balls' sums of the sweep's values written to `ball_chunks` between them where it is some
    /// ([`Transport::keep_ball_chunk_sums`]). A
    /// partitioned sweep runs its ranks on threads of their own, which install their sweeps into
    /// `pool`; it runs on the caller's thread, since a worker of `pool` waiting for the ranks
    /// would leave them one thread fewer, none on a pool of one.
    ///
    /// Errors: those of a partitioned step ([`pass_loop::step_on_rank`]) and of the diffusion
    /// ([`Diffusion::step`]).
    fn step(
        &mut self,
        pool: &ThreadPool,
        plan: &TransportPlan,
        diffusion: Option<&mut DiffusionSteps>,
        ball_chunks: Option<&mut BallChunkSums>,
        t: f64,
        h: f64,
    ) -> Result<(), VoxelError> {
        match self {
            CpuState::Whole(sweep) => pool.install(|| sweep.step(plan, t, h)),
            CpuState::Parts(parts) => parts.step(t, h)?,
        }
        if let Some(chunks) = ball_chunks {
            *chunks = pool.install(|| sweep::ball_chunk_sums(plan, self.u()));
        }
        match diffusion {
            Some(diffusion) => pool.install(|| diffusion.step(plan, self.u_mut(), t, h)),
            None => Ok(()),
        }
    }

    /// Whether the sweep takes the trees apart from the tissue ([`crate::transport::TreesApart`]).
    fn is_apart(&self) -> bool {
        match self {
            CpuState::Whole(sweep) => sweep.is_apart(),
            CpuState::Parts(parts) => parts.is_apart(),
        }
    }

    /// The amounts that entered and left through each boundary since time 0.
    fn totals(&self, plan: &TransportPlan) -> (Vec<f64>, Vec<f64>) {
        match self {
            CpuState::Whole(sweep) => sweep.totals(plan),
            CpuState::Parts(parts) => parts.totals(),
        }
    }

    /// The compensation's amount of each brick of the grid, then of each chunk of the nodes,
    /// since time 0.
    fn continuity_parts(&self) -> Vec<crate::reduce::Neumaier> {
        match self {
            CpuState::Whole(sweep) => sweep.continuity_parts().to_vec(),
            CpuState::Parts(parts) => parts.continuity_parts(),
        }
    }

    /// The passes of the steps so far.
    fn passes(&self) -> PassStats {
        match self {
            CpuState::Whole(_) => ONE_PASS,
            CpuState::Parts(parts) => parts.passes(),
        }
    }
}

/// The passes of every step of a sweep of the whole grid.
const ONE_PASS: PassStats = PassStats {
    min: 1,
    mean: 1.0,
    max: 1,
};

/// Where a transport runs and its state there.
#[derive(Debug)]
enum Backend {
    /// The CPU, on a rayon pool of its threads.
    Cpu {
        /// The pool, shared with the parts of a partitioned sweep.
        pool: Arc<ThreadPool>,
        /// The state.
        state: CpuState,
        /// The finite volumes and the step, shared with the cells coupled to the transport
        /// ([`crate::cells::Cells`]).
        plan: Arc<TransportPlan>,
        /// The implicit diffusion after each sweep, `None` where the field does not diffuse.
        diffusion: Option<Box<DiffusionSteps>>,
        /// The balls' sums of the last step's sweep, before its diffusion, for the tests: kept
        /// from the call of [`Transport::keep_ball_chunk_sums`] on, `None` before it.
        ball_chunks: Option<BallChunkSums>,
    },
    /// A CUDA device, in the precision of its flows.
    Cuda {
        /// The sweep.
        state: Box<dyn gpu::DeviceTransport>,
        /// Its flows, shared with the cells coupled to the transport.
        flows: FlowsIn,
    },
}

/// A transport of a field, advanced in steps of its step, each one sweep and the implicit
/// diffusion after it: on the CPU over its [`TransportPlan`] ([`Transport::new`]), on a CUDA
/// device over the flows built there ([`Transport::on_device`]).
///
/// On the CPU the concentrations are doubles and every result is the same bit for bit on any
/// number of threads. On a CUDA device they are in the precision of the flows, `float` or
/// `double`, and every result is the same bit for bit on every run of the same build on the same
/// device; in double the concentrations are the CPU's bits. The amounts and the boundary totals
/// are sums in double in a fixed order on either.
#[derive(Debug)]
pub struct Transport {
    /// The device's state.
    backend: Backend,
    /// The id of the field.
    field: String,
    /// The step in s.
    dt: f64,
    /// The wavefronts of the sweep.
    depth: usize,
    /// The Courant number of the step, from a CUDA device; computed when asked on the CPU.
    courant: f64,
    /// The cells: the tissue cells, then the nodes.
    cells: usize,
    /// The voxels of the grid along x, y and z.
    dims: [usize; 3],
    /// The boundaries ([`TransportPlan::boundaries`]).
    boundaries: Vec<Boundary>,
    /// The time in s.
    time: f64,
    /// The steps taken since time 0.
    steps: u64,
    /// The longest step taken since time 0, in s (0 before the first).
    longest: f64,
    /// The time in s at which the fixed point was last found within its range
    /// ([`Transport::check_fixed_point`]), 0 before the first check.
    checked: f64,
}

/// A wait until the device has run the launches queued, which [`Transport::advance_with`] passes
/// to its callback.
pub type Wait<'a> = dyn Fn() -> Result<(), VoxelError> + 'a;

/// The blood of a transport's tissue cells on a CUDA device, which the cells exchange with
/// ([`Transport::device_blood`]): the device addresses of its buffers after the steps queued and
/// the field's constants. A slot is a tissue cell where its word is no node's
/// ([`device_plan::NODE`]); its storage is `porosity * tissue * volume`, its tissue fraction the
/// `float` of its word's bits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct DeviceBlood {
    /// The concentration of each slot in mM, in the precision's `REAL`: the buffer of the current
    /// values, which the next step reads.
    pub u: u64,
    /// The amount of each slot in fixed point, an i64 of `1 / scale` mM um^3 (single precision
    /// alone): what the cells take the blood's amount from and write it back to.
    pub amount: u64,
    /// Where the cells book the amounts they take from the blood in fixed point (single precision
    /// alone): `transport::gpu::CONTINUITY_SLOTS` i64, a warp's sum added to one of them.
    pub exchanged: u64,
    /// The scale of the fixed point, `2^e`: an amount in mM um^3 is its units over it (1 in
    /// double).
    pub scale: f64,
    /// The transport's overflow word (single precision alone, else 0): set where an amount the
    /// cells write back leaves the fixed point's range (`transport::gpu::OVERFLOW_WORD`).
    pub overflow: u64,
    /// The word of each slot (`u32`).
    pub word: u64,
    /// The slot of each voxel (`u32`, [`plan::NONE`] where it is no cell): the flows' one map
    /// ([`device_plan::Flows::voxel_slots`]).
    pub voxel_slot: u64,
    /// The slots.
    pub slots: u64,
    /// The field's porosity.
    pub porosity: f64,
    /// The volume of a voxel in um^3.
    pub volume: f64,
    /// Whether the values are in single precision, with a fixed-point amount per slot.
    pub single: bool,
}

/// What the scale of the fixed-point amounts of a transport of `problem` on the flows `flows` with
/// the coefficients `coefficients`, the boundaries `boundaries`, the initial concentration
/// `initial` and the step `dt` follows from ([`gpu::FixedBounds::of`]): the tissue of every
/// voxel, the nodes' lumen, the flows into the cells across the boundaries (read from the device)
/// and the volume source, and the largest of the initial and the inflow concentrations.
///
/// Errors: [`VoxelError::Cuda`] where the copy of the boundary faces' flows fails.
fn fixed_bounds(
    problem: &PerfusionProblem,
    flows: &FlowsIn,
    coefficients: &TissueCoefficients,
    boundaries: &[Boundary],
    initial: f64,
    dt: f64,
) -> Result<gpu::FixedBounds, VoxelError> {
    let samples = crate::fractions::SAMPLES as u64;
    let tissue_samples: u64 = (problem.fractions.lumen_samples().par_iter())
        .map(|&m| samples - u64::from(m))
        .sum();
    let lumen: f64 = problem.graph.nodes.iter().map(|n| n.volume_um3).sum();
    let (inflows, rate) = match flows {
        FlowsIn::Single(f) => (f.boundary_flows()?, f.source.as_ref().map(|q| q.rate_per_s)),
        FlowsIn::Double(f) => (f.boundary_flows()?, f.source.as_ref().map(|q| q.rate_per_s)),
    };
    let c_max = (boundaries.iter()).fold(initial, |c, b| c.max(b.inflow.max()));
    Ok(gpu::FixedBounds::of(
        tissue_samples,
        coefficients.volume,
        coefficients.porosity,
        lumen,
        inflows,
        rate.unwrap_or(0.0),
        dt,
        c_max,
    ))
}

/// Errors: [`VoxelError::Contract`] with `message`.
fn invalid(message: String) -> VoxelError {
    VoxelError::Contract(ContractError::Invalid(message))
}

/// Refuses a partition with the trees apart ([`Partition::trees_apart`]) for the order of one
/// part with every node ([`SweepOrder::of_part`]): with the trees apart a part's order is its
/// [`TreesApart`] order.
///
/// Errors: [`VoxelError::Contract`] for a partition with the trees apart.
pub(crate) fn refuse_trees_apart(partition: &Partition) -> Result<(), VoxelError> {
    if partition.has_trees_apart() {
        return Err(invalid(
            "a partition with the trees apart: a part's order with every node in its chain \
             takes the trees in the chain; with the trees apart a part sweeps in the order of \
             the trees apart"
                .into(),
        ));
    }
    Ok(())
}

/// The rayon pool of `threads` threads of a transport of `plan` on the CPU.
///
/// Errors: [`VoxelError::Contract`] for a plan without a step ([`TransportPlan::with_step`]) and
/// 0 threads; [`VoxelError::Solver`] where the pool cannot be built.
fn cpu_pool(plan: &TransportPlan, threads: usize) -> Result<ThreadPool, VoxelError> {
    if plan.dt.is_nan() {
        return Err(invalid(
            "the transport's plan has no step yet: give it one with TransportPlan::with_step"
                .into(),
        ));
    }
    if threads == 0 {
        return Err(invalid(
            "a CPU device needs at least 1 thread, got 0 threads".into(),
        ));
    }
    (rayon::ThreadPoolBuilder::new().num_threads(threads).build())
        .map_err(|e| VoxelError::Solver(format!("a pool of {threads} threads: {e}")))
}

impl Transport {
    /// The transport of `plan` on the CPU at time 0 on a rayon pool of `threads` threads, every
    /// cell at the field's initial concentration, in double precision: the reference. Each step
    /// sweeps and then diffuses ([`Diffusion`] at the plan's step, built here).
    ///
    /// Errors: [`VoxelError::Contract`] for a plan without a step ([`TransportPlan::with_step`])
    /// and 0 threads; [`VoxelError::Solver`] where the pool cannot be built.
    pub fn new(plan: TransportPlan, threads: usize) -> Result<Transport, VoxelError> {
        let pool = cpu_pool(&plan, threads)?;
        let sweep = match plan.trees_apart() {
            Some(_) => pool.install(|| sweep::Sweep::apart(&plan)),
            None => sweep::Sweep::new(&plan),
        };
        let state = CpuState::Whole(Box::new(sweep));
        Transport::on_cpu_with(Arc::new(plan), pool, state)
    }

    /// [`Transport::new`] with the trees in one chain with the tissue ([`TransportPlan::order`],
    /// the well links on it) whatever the plan's links: the reference the sweep with the trees
    /// apart equals bit for bit, for the tests ([`crate::testing::transport_in_one_chain`]).
    ///
    /// Errors: those of [`Transport::new`].
    pub(crate) fn in_one_chain(
        plan: TransportPlan,
        threads: usize,
    ) -> Result<Transport, VoxelError> {
        let pool = cpu_pool(&plan, threads)?;
        let state = CpuState::Whole(Box::new(sweep::Sweep::new(&plan)));
        Transport::on_cpu_with(Arc::new(plan), pool, state)
    }

    /// The transport of `plan` on the CPU at time 0 as [`Transport::new`], its sweep cut into the
    /// parts of `partition`: one rank per card on a host thread of its own, the ranks exchanging
    /// what crosses the cuts on a [`crate::partition::HostExchange`], each rank's blocks on it,
    /// their sweeps on a rayon pool of `threads` threads. With the trees apart
    /// ([`Partition::trees_apart`]) each pass sweeps the inflow trees' nodes, the pass before the
    /// tissue and every block's tissue, and the step's end the draining trees' nodes, where the
    /// plan takes the trees apart ([`TransportPlan::trees_apart`]); else, and for a partition
    /// with the trees in the chain, each pass sweeps the tissue and the nodes that feed it in one
    /// chain ([`Transport::sweep_order`] names which). Every result equals [`Transport::new`]'s
    /// bit for bit; [`Transport::passes`] counts the passes of its steps.
    ///
    /// Errors: those of [`Transport::new`]; [`VoxelError::Contract`] for a partition of another
    /// grid.
    pub fn on_parts(
        plan: TransportPlan,
        partition: &Partition,
        threads: usize,
    ) -> Result<Transport, VoxelError> {
        if partition.dims() != plan.dims {
            return Err(invalid(format!(
                "a partition of a grid of {:?} voxels for a plan of {:?}",
                partition.dims(),
                plan.dims
            )));
        }
        let pool = Arc::new(cpu_pool(&plan, threads)?);
        let plan = Arc::new(plan);
        let parts = pool.install(|| parts::Parts::new(&plan, partition, &pool));
        let state = CpuState::Parts(Box::new(parts));
        Transport::on_cpu_with(plan, pool, state)
    }

    /// The transport of `plan` on the CPU at time 0 with the pool `pool` and the state `state`,
    /// and its diffusion in double precision.
    ///
    /// Errors: those of [`Diffusion::new`].
    fn on_cpu_with(
        plan: Arc<TransportPlan>,
        pool: impl Into<Arc<ThreadPool>>,
        state: CpuState,
    ) -> Result<Transport, VoxelError> {
        let pool = pool.into();
        let diffusion = pool.install(|| DiffusionSteps::new(&plan, Precision::Double))?;
        Ok(Transport {
            field: plan.field.clone(),
            dt: plan.dt,
            depth: match state.is_apart() {
                true => plan.trees_apart().map_or(0, |a| a.order().depth()),
                false => plan.order().depth(),
            },
            courant: f64::NAN,
            cells: plan.cells(),
            dims: plan.dims,
            boundaries: plan.boundaries.clone(),
            backend: Backend::Cpu {
                pool,
                state,
                plan,
                diffusion: diffusion.map(Box::new),
                ball_chunks: None,
            },
            time: 0.0,
            steps: 0,
            longest: 0.0,
            checked: 0.0,
        })
    }

    /// The transport of `field` through `problem` with `options` on the flows `flows` built on a
    /// CUDA device ([`DeviceFlows::build`]) at time 0, in steps of `dt` s, every cell at the
    /// field's initial concentration, in `precision`, the flows': the field's storages and
    /// diffusive conductances computed on the device from the tissue fractions, its Courant
    /// number there as a fixed-order extremum, its arrays checked against the device's free
    /// memory before any is allocated ([`crate::cuda::memory::transport_bytes`]).
    /// A field that is not advected steps every cell in one launch, the flows unread.
    ///
    /// Errors: [`VoxelError::Contract`] for a field the voxel transport does not take
    /// ([`contracts::voxel_field`]) or of another phase than `problem`'s
    /// ([`PerfusionProblem::phase`]), an inflow table that is no table, a `precision` other than
    /// the flows', flows of another problem, a step that is not finite and positive and a step
    /// at which a tissue cell's sink exceeds what its in-flow carries (the CPU's
    /// [`TransportPlan::with_step`], naming the voxel of the first such cell, its in-flow and its
    /// source); [`VoxelError::Memory`] where the
    /// transport does not fit the device beside its flows; [`VoxelError::Cuda`] where NVRTC or the
    /// driver fail.
    pub fn on_device(
        flows: &DeviceFlows,
        problem: &PerfusionProblem,
        field: &FieldSpec,
        options: &VoxelOptions,
        dt: f64,
        precision: Precision,
    ) -> Result<Transport, VoxelError> {
        if precision != flows.precision() {
            return Err(invalid(format!(
                "a transport in {precision:?} on flows built in {:?}: build them in the \
                 transport's precision",
                flows.precision()
            )));
        }
        let coefficients = plan::field_coefficients(problem, field)?;
        let coefficients = TissueCoefficients::of(problem, &coefficients);
        let boundaries = plan::boundaries_of(problem, field, options)?;
        let (cells, count) = match &flows.inner {
            FlowsIn::Single(f) => (f.cells, f.boundaries),
            FlowsIn::Double(f) => (f.cells, f.boundaries),
        };
        if count != boundaries.len() {
            return Err(invalid(format!(
                "the flows on the device have {count} boundaries, the transport's problem {}",
                boundaries.len()
            )));
        }
        let dims = problem.grid.dims;
        plan::check_dt(&field.id, dt)?;
        let (advect, initial) = (field.advection, field.initial);
        let bounds = fixed_bounds(
            problem,
            &flows.inner,
            &coefficients,
            &boundaries,
            initial,
            dt,
        )?;
        let state: Box<dyn gpu::DeviceTransport> = match &flows.inner {
            FlowsIn::Single(f) => Box::new(gpu::Sweep::new(
                f.clone(),
                coefficients,
                advect,
                initial,
                bounds,
                &field.id,
                dt,
            )?),
            FlowsIn::Double(f) => Box::new(gpu::Sweep::new(
                f.clone(),
                coefficients,
                advect,
                initial,
                bounds,
                &field.id,
                dt,
            )?),
        };
        let rate = state.rate();
        if let Some((voxel, q_in, source)) = state.uncarried_sink(dt)? {
            return Err(plan::sink_error(dims, voxel, q_in, source, dt));
        }
        let depth = match (advect, cells) {
            (_, 0) => 0,
            (true, _) => flows.depth(),
            (false, _) => 1,
        };
        Ok(Transport {
            backend: Backend::Cuda {
                state,
                flows: flows.inner.clone(),
            },
            field: field.id.clone(),
            dt,
            depth,
            courant: dt * rate,
            cells,
            dims,
            boundaries,
            time: 0.0,
            steps: 0,
            longest: 0.0,
            checked: 0.0,
        })
    }

    /// Advances the transport to the time `t_end` s, in steps of its step and the rest up to it:
    /// a rest of at most a step in one step, a rest of one to two steps in two equal steps (no
    /// sliver of a step, and no step above its step).
    ///
    /// Errors: [`VoxelError::Contract`] for a `t_end` that is not finite or before the time;
    /// [`VoxelError::Cuda`] where a copy or a launch on a CUDA device fails,
    /// [`VoxelError::Diffusion`] where a step's implicit diffusion does not reach its tolerance
    /// ([`VoxelError::FixedPoint`] in single precision on a CUDA device where an amount left the
    /// fixed point's range before it, as [`Transport::check_fixed_point`] names it), and
    /// [`VoxelError::Passes`] where a step of a partitioned sweep does not settle (the time then
    /// stays where it was, the state is undefined).
    pub fn advance(&mut self, t_end: f64) -> Result<(), VoxelError> {
        self.advance_with(t_end, |_, _, _| Ok(()))
    }

    /// [`Transport::advance`], calling `each` after each step with the time it reached in s, the
    /// steps taken since time 0 and a function that waits until the device has run them. On a
    /// CUDA device `each` comes once the step's launches are queued: a field that does not
    /// diffuse runs a few steps behind at most, one that diffuses waits for the device in each
    /// step, as the host reads its solve's dot products about twice an iteration. A caller that
    /// reports the wall time a step took waits first (on the CPU the step has run).
    ///
    /// Errors: those of [`Transport::advance`], and those of `each` and of the wait.
    pub fn advance_with(
        &mut self,
        t_end: f64,
        mut each: impl FnMut(f64, u64, &Wait<'_>) -> Result<(), VoxelError> + Send,
    ) -> Result<(), VoxelError> {
        if !(t_end.is_finite() && t_end >= self.time) {
            return Err(invalid(format!(
                "the transport advances to a finite time not before its time {} s, got {t_end} s",
                self.time
            )));
        }
        let (dt, start) = (self.dt, self.time);
        let boundaries = &self.boundaries;
        let (steps, longest) = (&mut self.steps, &mut self.longest);
        let mut count = |t: f64, h: f64, wait: &Wait<'_>| {
            *steps += 1;
            *longest = longest.max(h);
            each(t + h, *steps, wait)
        };
        match &mut self.backend {
            Backend::Cpu {
                pool,
                state,
                plan,
                diffusion,
                ball_chunks,
            } => steps_to(start, t_end, dt, |t, h| {
                let chunks = ball_chunks.as_mut();
                state.step(pool, plan, diffusion.as_deref_mut(), chunks, t, h)?;
                count(t, h, &|| Ok(()))
            })?,
            Backend::Cuda { state, .. } => {
                let (field, checked) = (&self.field, self.checked);
                steps_to(start, t_end, dt, |t, h| {
                    match state.step(boundaries, t, h) {
                        // A diffusion broken by an amount past the fixed point's range (a value
                        // gone NaN or past the scale) names that range, its cause.
                        Err(VoxelError::Diffusion { .. }) if state.fixed_overflow()? => {
                            return Err(VoxelError::FixedPoint {
                                field: field.clone(),
                                from: checked,
                                to: t + h,
                                c_max: state.concentration_bound().unwrap_or(f64::NAN),
                            });
                        }
                        other => other?,
                    }
                    count(t, h, &|| state.synchronize())
                })?
            }
        }
        self.time = t_end;
        Ok(())
    }

    /// Waits until the steps queued have run: on a CUDA device, which runs them behind the host;
    /// nothing on the CPU, whose steps have run when they return.
    ///
    /// Errors: [`VoxelError::Cuda`] where a step queued on the device failed.
    pub(crate) fn synchronize(&self) -> Result<(), VoxelError> {
        match &self.backend {
            Backend::Cpu { .. } => Ok(()),
            Backend::Cuda { state, .. } => state.synchronize(),
        }
    }

    /// The time in s.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// The number of steps taken since time 0.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// The free device memory in bytes the driver gave up for the graph of the step (its capture,
    /// instantiation and upload), measured as it was built; `None` on the CPU.
    pub fn graph_memory(&self) -> Option<u64> {
        match &self.backend {
            Backend::Cpu { .. } => None,
            Backend::Cuda { state, .. } => Some(state.graph_memory()),
        }
    }

    /// The longest step taken since time 0 in s, at most the step; 0 before the first.
    pub fn longest_step(&self) -> f64 {
        self.longest
    }

    /// The passes of the steps so far: of a sweep cut into the parts of a partition
    /// ([`Transport::on_parts`]), the fewest, the mean and the most of a step until no value
    /// received across a cut changed; 1 each for a sweep of the whole grid, on the CPU or a CUDA
    /// device.
    pub fn passes(&self) -> PassStats {
        match &self.backend {
            Backend::Cpu { state, .. } => state.passes(),
            Backend::Cuda { .. } => ONE_PASS,
        }
    }

    /// The plan on the CPU, `None` on a CUDA device, whose flows are on the device.
    pub fn plan(&self) -> Option<&TransportPlan> {
        match &self.backend {
            Backend::Cpu { plan, .. } => Some(plan),
            Backend::Cuda { .. } => None,
        }
    }

    /// On the CPU the concentration of each cell (mM, in the order of [`Transport::state`]) and
    /// the plan; `None` on a CUDA device.
    pub(crate) fn on_cpu(&self) -> Option<(&[f64], &TransportPlan)> {
        match &self.backend {
            Backend::Cpu { state, plan, .. } => Some((state.u(), plan)),
            Backend::Cuda { .. } => None,
        }
    }

    /// The plan on the CPU, which the cells coupled to the transport share; `None` on a CUDA
    /// device.
    pub(crate) fn cpu_plan(&self) -> Option<&Arc<TransportPlan>> {
        match &self.backend {
            Backend::Cpu { plan, .. } => Some(plan),
            Backend::Cuda { .. } => None,
        }
    }

    /// On the CPU the concentrations in mM of the tissue cells (the first cells, in the order of
    /// their voxels), for the cells to exchange with; `None` on a CUDA device, whose
    /// [`Transport::device_blood`] they take.
    pub(crate) fn tissue_mut(&mut self) -> Option<&mut [f64]> {
        match &mut self.backend {
            Backend::Cpu { state, plan, .. } => Some(&mut state.u_mut()[..plan.tissue_cells]),
            Backend::Cuda { .. } => None,
        }
    }

    /// On a CUDA device the blood of the tissue cells and the nodes after the steps queued
    /// ([`DeviceBlood`]) and the flows; `None` on the CPU.
    pub(crate) fn device_blood(&self) -> Option<(DeviceBlood, &FlowsIn)> {
        match &self.backend {
            Backend::Cpu { .. } => None,
            Backend::Cuda { state, flows } => Some((state.blood(), flows)),
        }
    }

    /// The id of the field.
    pub fn field(&self) -> &str {
        &self.field
    }

    /// The step in s.
    pub fn dt(&self) -> f64 {
        self.dt
    }

    /// The implicit diffusion of the steps so far ([`DiffusionTally`]): its diffusion number,
    /// its preconditioner, its iterations and its floor; `None` where the field does not diffuse.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy from the device fails.
    pub fn diffusion(&self) -> Result<Option<DiffusionTally>, VoxelError> {
        match &self.backend {
            Backend::Cpu { diffusion, .. } => Ok(diffusion.as_ref().map(|d| d.tally())),
            Backend::Cuda { state, .. } => state.diffusion(),
        }
    }

    /// The number of wavefronts of the sweep (one where the field is not advected, a single
    /// launch on a CUDA device): with the trees apart the inflow trees', the tissue's and the
    /// draining trees' together ([`crate::transport::TreesApart`]).
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// How the sweep orders the trees' nodes and the tissue: the trees apart where its plan takes
    /// them apart (on the CPU [`TransportPlan::trees_apart`], on a CUDA device
    /// [`DeviceFlows::apart`], each from the same flows), else the one chain.
    pub fn sweep_order(&self) -> contracts::VoxelSweepOrder {
        let apart = match &self.backend {
            Backend::Cpu { state, .. } => state.is_apart(),
            Backend::Cuda { flows, .. } => flows.apart().is_some(),
        };
        match apart {
            true => contracts::VoxelSweepOrder::TreesApart,
            false => contracts::VoxelSweepOrder::Chain,
        }
    }

    /// Opens the exchange of the blood on a CUDA device for a launch of the cells
    /// ([`gpu::DeviceTransport::open_exchange`]); nothing on the CPU.
    ///
    /// Errors: [`VoxelError::Contract`] where the cells launched since the transport's last step.
    pub(crate) fn open_exchange(&mut self) -> Result<(), VoxelError> {
        match &mut self.backend {
            Backend::Cpu { .. } => Ok(()),
            Backend::Cuda { state, .. } => state.open_exchange(),
        }
    }

    /// The way the sweep on a CUDA device comes by the well links ([`DeviceFlows::well_links`]);
    /// `None` on the CPU and without wells.
    pub fn well_links(&self) -> Option<contracts::VoxelWellLinks> {
        match &self.backend {
            Backend::Cpu { .. } => None,
            Backend::Cuda { flows, .. } => flows.well_links(),
        }
    }

    /// The Courant number of the step ([`TransportPlan::courant`]): on a CUDA device of the flows
    /// it holds, in its precision.
    pub fn courant(&self) -> f64 {
        match &self.backend {
            Backend::Cpu { plan, pool, .. } => pool.install(|| plan.courant(self.dt)),
            Backend::Cuda { .. } => self.courant,
        }
    }

    /// The number of cells: the tissue cells, then the nodes.
    pub fn cells(&self) -> usize {
        self.cells
    }

    /// The number of voxels of the grid.
    pub(crate) fn voxels(&self) -> usize {
        match &self.backend {
            Backend::Cpu { plan, .. } => plan.voxel_cell.len(),
            Backend::Cuda { flows, .. } => flows.voxels(),
        }
    }

    /// The boundaries, in the order of [`BoundaryTotals`] ([`TransportPlan::boundaries`]).
    pub fn boundaries(&self) -> &[Boundary] {
        &self.boundaries
    }

    /// The concentration of each voxel's blood in mM ([`crate::Grid::index`] order), `f32::NAN`
    /// outside the blood compartment (a held voxel, a voxel without tissue) and where a value is
    /// NaN.
    ///
    /// Errors: those of [`Transport::state`].
    pub fn tissue(&self) -> Result<Vec<f32>, VoxelError> {
        match &self.backend {
            Backend::Cpu {
                state, plan, pool, ..
            } => Ok(pool.install(|| voxel_values(state.u(), plan))),
            Backend::Cuda { state, .. } => state.tissue(),
        }
    }

    /// The levels of the field's multiscale image now, from level `first` to the coarsest
    /// ([`crate::store::OutputPlan::first`]), as the store writes them
    /// ([`crate::store::Store::write_field_levels`]): level 0 the concentration of each voxel's
    /// blood ([`Transport::tissue`]), each coarser level the mean of its blocks weighted by their
    /// blood volume fractions `porosity * tissue`, the bits of [`multiscale::coarse_levels`]. On
    /// the CPU they are made on its pool before this returns ([`multiscale::levels_from`]). On a
    /// CUDA device they are made on the device's stream after the steps queued and
    /// copied to one of [`PINNED_BUFFERS`] page-locked host buffers on a stream of their own,
    /// while the steps after go on; this waits only while every buffer holds levels not yet read
    /// ([`PendingLevels::wait`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch, the copy or a host buffer's allocation fails
    /// on a CUDA device.
    ///
    /// # Panics
    ///
    /// Where `first` is past the coarsest level.
    pub fn field_levels(&mut self, first: usize) -> Result<PendingLevels, VoxelError> {
        let dims = contracts::level_dims(self.dims);
        assert!(
            first < dims.len(),
            "first level {first} of an image of {} levels",
            dims.len()
        );
        match &mut self.backend {
            Backend::Cpu {
                pool, state, plan, ..
            } => Ok(PendingLevels::ready(
                first,
                pool.install(|| {
                    let values = voxel_values(state.u(), plan);
                    let weights: Vec<f32> = (plan.fractions.lumen_samples().par_iter())
                        .map(|&m| (plan.porosity * f64::from(tissue_of(m))) as f32)
                        .collect();
                    multiscale::levels_from(&dims, values, Some(&weights), first)
                }),
            )),
            Backend::Cuda { state, .. } => state.field_levels(first),
        }
    }

    /// The concentration of each node's lumen in mM, in the order of the graph's nodes.
    ///
    /// Errors: those of [`Transport::state`].
    pub fn nodes(&self) -> Result<Vec<f32>, VoxelError> {
        match &self.backend {
            Backend::Cpu { state, plan, .. } => Ok((state.u()[plan.tissue_cells..].iter())
                .map(|&u| u as f32)
                .collect()),
            Backend::Cuda { state, .. } => state.nodes(),
        }
    }

    /// The concentration of each cell in mM, in double: the tissue cells in the order of their
    /// voxels, then the nodes ([`TransportPlan::cells`]); from a CUDA device its values in the
    /// precision it runs in.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy from a CUDA device fails.
    pub fn state(&self) -> Result<Vec<f64>, VoxelError> {
        match &self.backend {
            Backend::Cpu { state, .. } => Ok(state.u().to_vec()),
            Backend::Cuda { state, .. } => state.state(),
        }
    }

    /// The remainder of each cell's amount over its storage times its concentration in mM um^3,
    /// in the order of [`Transport::state`]: in single precision on a CUDA device its amount in
    /// fixed point less `S u` (its storage in double), so that its amount is its storage times its
    /// concentration plus its remainder; 0 for each in double precision, on the CPU as on a
    /// device.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy from a CUDA device fails.
    ///
    /// For the tests alone (a voxel's conserved pool checked from outside), not part of the
    /// crate's API.
    #[doc(hidden)]
    pub fn remainders(&self) -> Result<Vec<f64>, VoxelError> {
        match &self.backend {
            Backend::Cpu { state, .. } => Ok(vec![0.0; state.u().len()]),
            Backend::Cuda { state, .. } => state.remainders(),
        }
    }

    /// Sets the concentration of each cell to `values` in mM, in the order of
    /// [`Transport::state`]; on a CUDA device rounded to the precision it runs in.
    ///
    /// Errors: [`VoxelError::Contract`] for a length other than the cells' and a value that is
    /// not finite and `>= 0`; [`VoxelError::Cuda`] where the copy to a CUDA device fails.
    pub fn set_state(&mut self, values: &[f64]) -> Result<(), VoxelError> {
        if values.len() != self.cells {
            return Err(invalid(format!(
                "a transport's state has a concentration per cell, {}, got {}",
                self.cells,
                values.len()
            )));
        }
        if let Some((c, u)) =
            (values.iter().enumerate()).find(|(_, u)| !(u.is_finite() && **u >= 0.0))
        {
            return Err(invalid(format!(
                "a concentration must be finite and >= 0, got {u} at cell {c}"
            )));
        }
        match &mut self.backend {
            Backend::Cpu { state, .. } => state.u_mut().copy_from_slice(values),
            Backend::Cuda { state, .. } => state.set_state(values)?,
        }
        Ok(())
    }

    /// The amounts in the tissue's share of the field's phase and in the lumen.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch or a copy on a CUDA device fails.
    pub fn amounts(&self) -> Result<Amounts, VoxelError> {
        let (tissue, lumen) = match &self.backend {
            Backend::Cpu {
                pool, state, plan, ..
            } => pool.install(|| sweep::amounts(plan, state.u())),
            Backend::Cuda { state, .. } => state.amounts()?,
        };
        Ok(Amounts { tissue, lumen })
    }

    /// The balance residual in the units of the fixed-point amounts of single precision on a
    /// CUDA device: `amount(t) - amount(0) - inflow + outflow - continuity - exchanged`, every
    /// term an integer sum, so exactly 0 where the step books what it moves; `None` in double
    /// and on the CPU, whose amounts are floating-point sums.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch or a copy on a CUDA device fails.
    pub fn fixed_balance(&self) -> Result<Option<i128>, VoxelError> {
        match &self.backend {
            Backend::Cpu { .. } => Ok(None),
            Backend::Cuda { state, .. } => state.fixed_balance(),
        }
    }

    /// Makes each step's diffusion in double restart its conjugate gradient once, at its first
    /// convergence, on the CPU and on a CUDA device alike, for the tests
    /// ([`crate::testing::restart_the_diffusion_once_a_step`]); nothing where nothing diffuses.
    pub(crate) fn restart_the_diffusion_once_a_step(&mut self) {
        match &mut self.backend {
            Backend::Cpu { diffusion, .. } => {
                if let Some(diffusion) = diffusion {
                    diffusion.restart_once_a_step();
                }
            }
            Backend::Cuda { state, .. } => state.restart_once_a_step(),
        }
    }

    /// On a CUDA device the graph of a step dropped, as flows without cells have none, for the
    /// tests ([`crate::testing::drop_step_graph`]); nothing on the CPU.
    pub(crate) fn drop_step_graph(&mut self) {
        if let Backend::Cuda { state, .. } = &mut self.backend {
            state.drop_graph();
        }
    }

    /// Checks that the fixed-point amounts of single precision on a CUDA device stayed within
    /// their range since time 0 (`transport::gpu::OVERFLOW_WORD`, read from the device): a run
    /// checks at every stop, its output times and its end among them. Nothing to check in double
    /// and on the CPU.
    ///
    /// Errors: [`VoxelError::FixedPoint`] where an amount left the range, naming the field, the
    /// time of the last check and the time now, and the largest concentration the scale holds;
    /// [`VoxelError::Cuda`] where the copy fails.
    pub fn check_fixed_point(&mut self) -> Result<(), VoxelError> {
        let Backend::Cuda { state, .. } = &self.backend else {
            return Ok(());
        };
        if state.fixed_overflow()? {
            return Err(VoxelError::FixedPoint {
                field: self.field.clone(),
                from: self.checked,
                to: self.time,
                c_max: state.concentration_bound().unwrap_or(f64::NAN),
            });
        }
        self.checked = self.time;
        Ok(())
    }

    /// The largest concentration in mM the scale of the fixed-point amounts holds in single
    /// precision on a CUDA device (1 mM for a field whose initial and inflow concentrations are
    /// 0); `None` in double and on the CPU.
    pub(crate) fn concentration_bound(&self) -> Option<f64> {
        match &self.backend {
            Backend::Cpu { .. } => None,
            Backend::Cuda { state, .. } => state.concentration_bound(),
        }
    }

    /// In single precision on a CUDA device the scale of the fixed-point amounts set for the
    /// concentrations up to `c_max` mM, before the first step: for a field the cells feed, whose
    /// concentrations no initial or inflow value bounds ([`crate::cells::Cells::new`]); nothing in
    /// double and on the CPU.
    ///
    /// Errors: [`VoxelError::Contract`] after the first step, and where the scale refuses `c_max`
    /// (its exponent out of its range); [`VoxelError::Cuda`] where a copy or a launch fails.
    pub(crate) fn bound_concentrations(&mut self, c_max: f64) -> Result<(), VoxelError> {
        if self.steps > 0 {
            return Err(invalid(format!(
                "the scale of field '{}' is set before its first step, at {} steps",
                self.field, self.steps
            )));
        }
        match &mut self.backend {
            Backend::Cpu { .. } => Ok(()),
            Backend::Cuda { state, .. } => state.bound_concentrations(c_max),
        }
    }

    /// In single precision on a CUDA device the total of every slot of the continuity's amounts set
    /// to `units` and the base of the balance moved with them, as if a long run had booked so much,
    /// for the tests of long runs ([`crate::testing::preload_continuity`]); nothing otherwise.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    pub(crate) fn preload_continuity(&mut self, units: i64) -> Result<(), VoxelError> {
        match &mut self.backend {
            Backend::Cpu { .. } => Ok(()),
            Backend::Cuda { state, .. } => state.preload_continuity(units),
        }
    }

    /// On a CUDA device the value of the first tissue cell set to NaN, its amount kept, past the
    /// checks of [`Transport::set_state`], for the tests ([`crate::testing::poison_a_value`]);
    /// nothing on the CPU.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    pub(crate) fn poison_a_value(&mut self) -> Result<(), VoxelError> {
        match &mut self.backend {
            Backend::Cpu { .. } => Ok(()),
            Backend::Cuda { state, .. } => state.poison_a_value(),
        }
    }

    /// In single precision on a CUDA device the exponent `e` of the fixed point and each cell's
    /// amount in it, in the order of [`Transport::state`], for the tests
    /// ([`crate::testing::fixed_amounts`]); `None` in double and on the CPU.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy fails.
    pub(crate) fn fixed_amounts(&self) -> Result<Option<(i32, Vec<i64>)>, VoxelError> {
        match &self.backend {
            Backend::Cpu { .. } => Ok(None),
            Backend::Cuda { state, .. } => state.fixed_amounts(),
        }
    }

    /// The rate `q_in / S` of each cell in 1/s, whose greatest times the step is the Courant
    /// number ([`Transport::courant`]), for the tests ([`crate::testing::sweep_rates`]): on the
    /// CPU from the plan's in-flows ([`TransportPlan::in_flows`]), which are 0 where the field is
    /// not advected (its plan carries no flows, [`TransportPlan::new`]); on a CUDA device 0
    /// there too, as its kernel does not read the flows of a field that is not advected.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch or a copy on a CUDA device fails.
    pub(crate) fn rates(&self) -> Result<Vec<f64>, VoxelError> {
        match &self.backend {
            Backend::Cpu { pool, plan, .. } => Ok(pool.install(|| {
                let in_flows = plan.in_flows();
                (in_flows.iter().zip(plan.storage()))
                    .map(|(q, s)| q / s)
                    .collect()
            })),
            Backend::Cuda { state, .. } => state.rates(),
        }
    }

    /// Keeps the balls' sums of each step's sweep from the next step on, before its diffusion
    /// moves the values they are taken from, for the tests ([`Transport::ball_chunk_sums`]): on
    /// the CPU; a CUDA device keeps its tasks' sums anyway.
    pub(crate) fn keep_ball_chunk_sums(&mut self) {
        if let Backend::Cpu { ball_chunks, .. } = &mut self.backend {
            ball_chunks.get_or_insert_with(Vec::new);
        }
    }

    /// The sums of the in-flows into each ball's node from one of its wells and of their terms
    /// `q u'` per 32 rows of the well's box in the last step, by well and chunk, for the tests
    /// ([`crate::testing::sweep_ball_chunks`]): a CUDA device's tasks' sums as it holds them, on
    /// the CPU from the sweep's values of the step ([`sweep::ball_chunk_sums`]), kept since
    /// [`Transport::keep_ball_chunk_sums`]; of the nodes some ball's link flows into.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy on a CUDA device fails;
    /// [`VoxelError::Contract`] on the CPU where its sums were not kept before the step.
    pub(crate) fn ball_chunk_sums(&self) -> Result<BallChunkSums, VoxelError> {
        match &self.backend {
            Backend::Cpu { ball_chunks, .. } => ball_chunks.clone().ok_or_else(|| {
                invalid(
                    "the CPU keeps the balls' sums of its sweep from the call of \
                     keep_ball_chunk_sums on"
                        .into(),
                )
            }),
            Backend::Cuda { state, .. } => state.ball_chunk_sums(),
        }
    }

    /// The sweep's sums per part before they are combined, for the tests
    /// ([`crate::testing::sweep_parts`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch or a copy on a CUDA device fails.
    pub(crate) fn sum_parts(&self) -> Result<SumParts, VoxelError> {
        match &self.backend {
            Backend::Cpu {
                pool, state, plan, ..
            } => Ok(SumParts {
                amounts: pool.install(|| sweep::amount_parts(plan, state.u())),
                continuity: state.continuity_parts(),
            }),
            Backend::Cuda { state, .. } => state.sum_parts(),
        }
    }

    /// The amounts that entered and left through each boundary since time 0, and the amount
    /// the compensation of the continuity residual added.
    ///
    /// Blood that enters at an inflow root or held voxel (an arterial or portal root or bead, a
    /// lobule's portal vein) carries the inflow concentration of its tag; at an outflow (a venous
    /// root or bead, a central vein: backflow), 0 unless the study gives the tag one. Blood that
    /// leaves carries the concentration of the cell it leaves. The held links of an inflow also
    /// diffuse towards the inflow concentration (a Dirichlet boundary, as the finite elements'
    /// beads); those of an outflow do not (the finite elements' natural condition), and roots do
    /// not. The sweep books a face's blood, entering at the inflow concentration at the step's
    /// end or leaving at the cell's new value; the diffusion books a link's flux at the step's
    /// end ([`Diffusion`]) by its sign: a field diffusing back into an inflow's held voxel leaves
    /// through it.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy from a CUDA device fails.
    pub fn boundary(&self) -> Result<BoundaryTotals, VoxelError> {
        let (inflow, outflow, continuity) = match &self.backend {
            Backend::Cpu {
                state,
                plan,
                diffusion,
                ..
            } => {
                let (mut inflow, mut outflow) = state.totals(plan);
                if let Some(diffusion) = diffusion {
                    diffusion.add_totals(&mut inflow, &mut outflow);
                }
                (
                    inflow,
                    outflow,
                    sweep::continuity(&state.continuity_parts()),
                )
            }
            Backend::Cuda { state, .. } => state.totals()?,
        };
        Ok(BoundaryTotals {
            inflow,
            outflow,
            continuity,
        })
    }
}

/// The concentration of each voxel's blood of the CPU's values `u` of `plan`'s cells, `f32::NAN`
/// where the voxel is no cell or its value is NaN ([`as_value`]), on the threads of the rayon
/// pool it is called in.
fn voxel_values(u: &[f64], plan: &TransportPlan) -> Vec<f32> {
    (plan.voxel_cell.par_iter())
        .map(|&c| {
            if c == NONE {
                f32::NAN
            } else {
                as_value(u[c as usize])
            }
        })
        .collect()
}

/// A concentration `u` as a `float` of the store, `f32::NAN`'s bits where it is NaN (the bits a
/// conversion keeps are the CPU's or the device's own): a state that diverged has the same bits
/// on either.
pub(crate) fn as_value(u: f64) -> f32 {
    let value = u as f32;
    if value.is_nan() { f32::NAN } else { value }
}

/// Calls `step(t, h)` for each step from `start` to `t_end` in steps of `dt`, and the rest up to
/// it: a rest of at most a step (up to a relative 1e-9) in one step, a rest of one to two steps
/// in two equal steps.
///
/// Errors: the first error of `step`.
fn steps_to(
    start: f64,
    t_end: f64,
    dt: f64,
    mut step: impl FnMut(f64, f64) -> Result<(), VoxelError>,
) -> Result<(), VoxelError> {
    let mut k = 0u64;
    loop {
        let t = start + k as f64 * dt;
        let rest = t_end - t;
        if rest <= 0.0 {
            return Ok(());
        }
        // A relative tolerance, like `stops`: `start + k dt` is rounded, and a rest of
        // `dt (1 + 1e-15)` is one step.
        if rest <= dt * (1.0 + 1e-9) {
            return step(t, rest.min(dt));
        }
        if rest < 2.0 * dt {
            // Halves below `dt`: `rest / 2` is exact.
            let half = 0.5 * rest;
            step(t, half)?;
            return step(t + half, half);
        }
        step(t, dt)?;
        k += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::steps_to;

    #[test]
    fn a_step_that_is_not_exactly_representable_takes_no_extra_steps() {
        // 0.1 s to curve stops every second: `start + k dt` rounds below the stop in some
        // seconds, and a rest of `dt (1 + 1e-15)` is still one step: 300 s take 3000 steps, none
        // above dt or below dt / 2.
        let dt = 0.1;
        let mut steps = Vec::new();
        for second in 0..300 {
            let (start, end) = (f64::from(second), f64::from(second + 1));
            steps_to(start, end, dt, |_, h| {
                steps.push(h);
                Ok(())
            })
            .unwrap();
        }
        assert_eq!(steps.len(), 3000);
        assert!(steps.iter().all(|&h| h <= dt && h >= 0.5 * dt), "{steps:?}");
    }
}
