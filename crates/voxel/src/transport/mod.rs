//! The transport of a field by the blood: conservative explicit finite volumes through the
//! tissue's blood (a concentration per free voxel) and the trees' lumen (one per vessel node),
//! with the steady flows of the perfusion.
//!
//! The semi-discrete scheme is in flux form, `S_c du_c/dt = sum_f +-F_f` over the faces of each
//! cell `c` with its storage `S_c` ([`TransportPlan`]): each face's flux `F_f = Q_f u_f +
//! D_f (u_up - u_down)` is taken from one cell and added to the other, so the amount changes
//! only through the boundary. The upwind value `u_f` is reconstructed by MUSCL with the van Leer
//! limiter along lines of tissue voxels and chains of nodes, and first-order upwind at
//! bifurcations, wells, beads and roots. A step is Heun's method (SSP-RK2), a convex
//! combination of forward Euler steps, so under the step limit of
//! [`TransportPlan::stable_dt`] no concentration goes negative.
//!
//! The perfusion's flows conserve volume per cell only to its residual: a cell's net outflow,
//! its continuity residual `d_c` ([`TransportPlan::continuity`]), is small but not 0, and in
//! flux form a constant field would drift by `u d_c / S_c`. As finite volume codes do with an
//! imperfectly continuous flux field (OpenFOAM's `- Sp(div(phi), T)`), the scheme compensates
//! it: `S_c du_c/dt = sum_f +-F_f + u_c d_c`, the term evaluated with the same concentrations as
//! the stage's fluxes. A constant field then stays constant to rounding, and the amount changes
//! through the boundary and by the compensation's integral, which the transport accounts for
//! ([`BoundaryTotals::continuity`]).
//!
//! The step is multirate ([`levels`]): each cell steps with `dt / 2^l` for the least level `l`
//! at which it is stable, the base step `dt` set by the slow cells
//! ([`TransportPlan::base_dt`]); each face steps at the finer level of its two cells, so a
//! vessel node takes many short steps while the tissue around it takes one. The cells of each
//! level take a Heun step at the end of each of the level's intervals, with the faces of the
//! level, the register of their finer faces (the time integral of those faces' fluxes, which the
//! finer cells applied at once) and their compensation: each face's flux reaches both its cells,
//! the amount stays exact whatever the levels and a constant stays constant. Within its interval
//! the finer levels read a cell linearly in time between its value and a forward Euler
//! prediction of its value at the interval's end, bounded so that its step stays non-negative:
//! the coupling across levels is second order in time. At or below the stable step
//! ([`TransportPlan::stable_dt`]) every cell is at level 0 and the scheme is single rate.
//!
//! The CPU runs the scheme in double precision, the reference. A CUDA device runs the same scheme
//! step for step with its concentrations in `float` or `double`: the faces of each level grouped
//! by kind, a launch per level's faces and per level's cells, the launches of a base step
//! captured once into a CUDA graph; the amounts, the boundary's inflow and outflow and the
//! compensation's amount summed in double in a fixed order.
//!
//! A plan given its step by [`TransportPlan::with_step`] runs the implicit scheme that replaces
//! the explicit one: first-order upwind backward Euler, `S_c (u_c' - u_c) =
//! dt sum_in Q_f (u_up' - u_c') + dt sum_f D_f (u_nb - u_c)` with the blood entering at a
//! boundary at its inflow concentration at the step's end, solved exactly by one sweep over the
//! wavefronts of the plan's order ([`SweepOrder`]), each cell after the cells upwind of it. The
//! advection takes any step; the explicit diffusion bounds it ([`TransportPlan::bound_dt`]). The
//! cell drops its continuity residual's term at its new value, which the compensation's amount
//! books, and a constant field stays constant. A CUDA device runs the sweep a launch per
//! wavefront, the launches of a step captured once into a CUDA graph: in double the CPU's bits,
//! in single its values within 1e-5 of them and its balance closed by the cells' registers.

mod cpu;
pub(crate) mod cuda;
pub(crate) mod gpu;
pub(crate) mod layout;
pub mod levels;
pub mod order;
pub(crate) mod plan;
mod slots;
mod sweep;
mod wells;

use contracts::{ContractError, Precision};
use rayon::ThreadPool;
use rayon::prelude::*;

use crate::{Device, VoxelError};

pub use cuda::LEVELS_LIMIT as CUDA_LEVELS_LIMIT;
pub use order::{OrderTimes, SweepOrder};
pub use plan::{Boundary, DIFFUSION_SAFETY, InflowTable, PlanSizes, TransportPlan};

use plan::Scheme;

/// The amounts of the field in the two compartments the blood carries it in, in mM um^3.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Amounts {
    /// In the sinusoidal blood of the tissue: `sum S_c u_c` over the tissue cells.
    pub blood: f64,
    /// In the lumen of the trees: `sum S_n u_n` over the vessel nodes.
    pub lumen: f64,
}

/// The amounts of the field that crossed each boundary since time 0, in mM um^3, in the order of
/// [`TransportPlan::boundaries`] (per bead tag, then per root), and the amount the compensation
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

/// Where a transport runs and its state there.
#[derive(Debug)]
enum Backend {
    /// The CPU, on a rayon pool of the device's threads.
    Cpu {
        /// The pool.
        pool: ThreadPool,
        /// The state.
        state: CpuState,
    },
    /// A CUDA device, in the precision asked.
    Cuda(Box<dyn gpu::DeviceTransport>),
}

/// The state of a transport on the CPU, of the scheme its plan's step is for.
#[derive(Debug)]
enum CpuState {
    /// The explicit multirate scheme.
    Multirate(Box<cpu::Cpu>),
    /// The implicit sweep.
    Sweep(Box<sweep::Sweep>),
}

impl CpuState {
    /// The concentration of each cell in mM.
    fn u(&self) -> &[f64] {
        match self {
            CpuState::Multirate(state) => &state.u,
            CpuState::Sweep(state) => &state.u,
        }
    }

    /// The concentration of each cell in mM, to set.
    fn u_mut(&mut self) -> &mut [f64] {
        match self {
            CpuState::Multirate(state) => &mut state.u,
            CpuState::Sweep(state) => &mut state.u,
        }
    }

    /// One step of `plan` from `t` by `h` s.
    fn step(&mut self, plan: &TransportPlan, t: f64, h: f64) {
        match self {
            CpuState::Multirate(state) => state.step(plan, t, h),
            CpuState::Sweep(state) => state.step(plan, t, h),
        }
    }

    /// The amounts in the tissue's blood and in the lumen.
    fn amounts(&self, plan: &TransportPlan) -> (f64, f64) {
        match self {
            CpuState::Multirate(state) => state.amounts(plan),
            CpuState::Sweep(state) => state.amounts(plan),
        }
    }

    /// The inflow and the outflow of each boundary and the compensation's amount.
    fn totals(&self, plan: &TransportPlan) -> (Vec<f64>, Vec<f64>, f64) {
        match self {
            CpuState::Multirate(state) => {
                let (inflow, outflow) = state.totals(plan);
                (inflow, outflow, state.continuity())
            }
            CpuState::Sweep(state) => {
                let (inflow, outflow) = state.totals(plan);
                (inflow, outflow, state.continuity())
            }
        }
    }
}

/// A transport of a field over its [`TransportPlan`], advanced in base steps of the plan's step:
/// each one sweep ([`TransportPlan::with_step`]) or a step over the plan's levels
/// ([`TransportPlan::with_dt`]).
///
/// On the CPU the concentrations are doubles and every result is the same bit for bit on any
/// number of threads. On a CUDA device they are in the precision asked, `float` or `double`, and
/// every result is the same bit for bit on every run of the same build on the same device. The
/// amounts and the boundary totals are sums in double in a fixed order on either.
#[derive(Debug)]
pub struct Transport {
    /// The finite volumes and the step.
    plan: TransportPlan,
    /// The device's state.
    backend: Backend,
    /// The time in s.
    time: f64,
    /// The steps taken since time 0.
    steps: u64,
    /// The longest step taken since time 0, in s (0 before the first).
    longest: f64,
}

/// A wait until the device has run the launches queued, which [`Transport::advance_with`] passes
/// to its callback.
pub type Wait<'a> = dyn Fn() -> Result<(), VoxelError> + 'a;

impl Transport {
    /// The transport of `plan` on `device` at time 0, every cell at the field's initial
    /// concentration. The CPU ([`Device::Cpu`]) runs in double precision whatever `precision`
    /// asks: it is the reference. A CUDA device ([`Device::Cuda`]) runs in `precision`, its
    /// arrays sized from the plan's counts and checked against the device's free memory before
    /// any is allocated ([`crate::cuda::memory::transport_bytes_of`], and
    /// [`crate::cuda::memory::sweep_bytes`] for the sweep).
    ///
    /// Errors: [`VoxelError::Contract`] for a plan without a step ([`TransportPlan::with_step`],
    /// [`TransportPlan::with_dt`]) or whose faces are released
    /// ([`TransportPlan::faces_released`]) and a CPU of 0 threads;
    /// [`VoxelError::Solver`] where its pool cannot be built; [`VoxelError::Memory`] where the
    /// transport does not fit the CUDA device;
    /// [`VoxelError::Levels`] for more levels than a CUDA device takes ([`CUDA_LEVELS_LIMIT`]),
    /// naming the longest base step within it; [`VoxelError::Capacity`] for more faces than its
    /// links index (2^31); [`VoxelError::Cuda`] where NVRTC or the driver
    /// fail.
    pub fn new(
        mut plan: TransportPlan,
        device: &Device,
        precision: Precision,
    ) -> Result<Transport, VoxelError> {
        plan.ensure_faces()?;
        let Some(scheme) = plan.scheme else {
            return Err(VoxelError::Contract(ContractError::Invalid(
                "the transport's plan has no step yet: give it one with TransportPlan::with_step \
                 (or TransportPlan::with_dt)"
                    .into(),
            )));
        };
        let backend = match device {
            Device::Cpu { threads } => {
                let threads = *threads;
                if threads == 0 {
                    return Err(VoxelError::Contract(ContractError::Invalid(
                        "a CPU device needs at least 1 thread, got 0 threads".into(),
                    )));
                }
                let pool = (rayon::ThreadPoolBuilder::new().num_threads(threads).build())
                    .map_err(|e| VoxelError::Solver(format!("a pool of {threads} threads: {e}")))?;
                let state = match scheme {
                    Scheme::Multirate => CpuState::Multirate(Box::new(cpu::Cpu::new(&plan)?)),
                    Scheme::Sweep => CpuState::Sweep(Box::new(sweep::Sweep::new(&plan))),
                };
                Backend::Cpu { pool, state }
            }
            Device::Cuda(device) => {
                let state: Box<dyn gpu::DeviceTransport> = match (scheme, precision) {
                    (Scheme::Sweep, Precision::Single) => {
                        Box::new(gpu::Sweep::<f32>::new(&plan, device)?)
                    }
                    (Scheme::Sweep, Precision::Double) => {
                        Box::new(gpu::Sweep::<f64>::new(&plan, device)?)
                    }
                    (Scheme::Multirate, Precision::Single) => {
                        Box::new(cuda::Gpu::<f32>::new(&plan, device)?)
                    }
                    (Scheme::Multirate, Precision::Double) => {
                        Box::new(cuda::Gpu::<f64>::new(&plan, device)?)
                    }
                };
                // The device holds the faces now: the host keeps what the outputs read.
                plan.release_faces();
                Backend::Cuda(state)
            }
        };
        Ok(Transport {
            plan,
            backend,
            time: 0.0,
            steps: 0,
            longest: 0.0,
        })
    }

    /// Advances the transport to the time `t_end` s, in base steps of the plan's step and the
    /// rest up to it: a rest of at most a step in one step, a rest of one to two steps in two
    /// equal steps (no sliver of a step, and no step above the plan's). A shorter base step
    /// keeps the plan's levels and shortens each level's step alike.
    ///
    /// Errors: [`VoxelError::Contract`] for a `t_end` that is not finite or before the time;
    /// [`VoxelError::Cuda`] where a copy or a launch on a CUDA device fails (the time then stays
    /// where it was, the state is undefined).
    pub fn advance(&mut self, t_end: f64) -> Result<(), VoxelError> {
        self.advance_with(t_end, |_, _, _| Ok(()))
    }

    /// [`Transport::advance`], calling `each` after each base step with the time it reached in s,
    /// the base steps taken since time 0 and a function that waits until the device has run
    /// them. On a CUDA device `each` comes once the step's launches are queued, which the device
    /// runs a few base steps behind at most; a caller that reports the wall time a step took
    /// waits first (on the CPU the step has run).
    ///
    /// Errors: those of [`Transport::advance`], and those of `each` and of the wait.
    pub fn advance_with(
        &mut self,
        t_end: f64,
        mut each: impl FnMut(f64, u64, &Wait<'_>) -> Result<(), VoxelError> + Send,
    ) -> Result<(), VoxelError> {
        if !(t_end.is_finite() && t_end >= self.time) {
            return Err(VoxelError::Contract(ContractError::Invalid(format!(
                "the transport advances to a finite time not before its time {} s, got {t_end} s",
                self.time
            ))));
        }
        let dt = self.plan.dt;
        let start = self.time;
        let plan = &self.plan;
        let (steps, longest) = (&mut self.steps, &mut self.longest);
        let mut count = |t: f64, h: f64, wait: &Wait<'_>| {
            *steps += 1;
            *longest = longest.max(h);
            each(t + h, *steps, wait)
        };
        match &mut self.backend {
            Backend::Cpu { pool, state } => pool.install(|| {
                base_steps(start, t_end, dt, |t, h| {
                    state.step(plan, t, h);
                    count(t, h, &|| Ok(()))
                })
            })?,
            Backend::Cuda(state) => base_steps(start, t_end, dt, |t, h| {
                state.step(plan, t, h)?;
                count(t, h, &|| state.synchronize())
            })?,
        }
        self.time = t_end;
        Ok(())
    }

    /// The time in s.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// The number of base steps taken since time 0.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// The free device memory in bytes the driver gave up for the graph of the base step (its
    /// capture, instantiation and upload), measured as it was built; `None` on the CPU.
    pub fn graph_memory(&self) -> Option<u64> {
        match &self.backend {
            Backend::Cpu { .. } => None,
            Backend::Cuda(state) => Some(state.graph_memory()),
        }
    }

    /// The longest base step taken since time 0 in s, at most the plan's step; 0 before the
    /// first.
    pub fn longest_step(&self) -> f64 {
        self.longest
    }

    /// The plan; on a CUDA device with its faces released ([`TransportPlan::faces_released`]),
    /// which the device holds.
    pub fn plan(&self) -> &TransportPlan {
        &self.plan
    }

    /// The concentration of each voxel's blood in mM ([`crate::Grid::index`] order), NaN outside
    /// the blood compartment (a bead voxel, a voxel without tissue).
    ///
    /// Errors: those of [`Transport::state`].
    pub fn tissue(&self) -> Result<Vec<f32>, VoxelError> {
        let u = match &self.backend {
            Backend::Cpu { state, .. } => state.u(),
            Backend::Cuda(state) => return state.tissue(&self.plan),
        };
        let plan = &self.plan;
        Ok(self.install(|| {
            (plan.voxel_cell.par_iter())
                .map(|&c| {
                    if c == plan::NONE {
                        f32::NAN
                    } else {
                        u[c as usize] as f32
                    }
                })
                .collect()
        }))
    }

    /// The concentration of each node's lumen in mM, in the order of the graph's nodes.
    ///
    /// Errors: those of [`Transport::state`].
    pub fn nodes(&self) -> Result<Vec<f32>, VoxelError> {
        let u = match &self.backend {
            Backend::Cpu { state, .. } => state.u(),
            Backend::Cuda(state) => return state.nodes(),
        };
        Ok((u[self.plan.tissue_cells..].iter())
            .map(|&u| u as f32)
            .collect())
    }

    /// The concentration of each cell in mM, in double: the tissue cells, then the nodes
    /// ([`TransportPlan::cells`]); from a CUDA device its values in the precision it runs in.
    ///
    /// Errors: [`VoxelError::Cuda`] where the copy from a CUDA device fails.
    pub fn state(&self) -> Result<Vec<f64>, VoxelError> {
        match &self.backend {
            Backend::Cpu { state, .. } => Ok(state.u().to_vec()),
            Backend::Cuda(state) => state.state(&self.plan),
        }
    }

    /// Sets the concentration of each cell to `values` in mM, in the order of
    /// [`Transport::state`]; on a CUDA device rounded to the precision it runs in.
    ///
    /// Errors: [`VoxelError::Contract`] for a length other than the cells' and a value that is
    /// not finite and `>= 0`; [`VoxelError::Cuda`] where the copy to a CUDA device fails.
    pub fn set_state(&mut self, values: &[f64]) -> Result<(), VoxelError> {
        let invalid = |message: String| VoxelError::Contract(ContractError::Invalid(message));
        if values.len() != self.plan.cells() {
            return Err(invalid(format!(
                "a transport's state has a concentration per cell, {}, got {}",
                self.plan.cells(),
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
            Backend::Cuda(state) => state.set_state(&self.plan, values)?,
        }
        Ok(())
    }

    /// The amounts in the tissue's blood and in the lumen.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch or a copy on a CUDA device fails.
    pub fn amounts(&self) -> Result<Amounts, VoxelError> {
        let (blood, lumen) = match &self.backend {
            Backend::Cpu { pool, state } => pool.install(|| state.amounts(&self.plan)),
            Backend::Cuda(state) => state.amounts()?,
        };
        Ok(Amounts { blood, lumen })
    }

    /// The amounts that entered and left through each boundary since time 0, and the amount
    /// the compensation of the continuity residual added.
    ///
    /// Blood that enters at an arterial or portal root or bead carries the inflow concentration
    /// of its tag; at a venous root or bead (backflow), 0 unless the study gives the tag one.
    /// Blood that leaves carries the concentration of the cell it leaves. Arterial and portal
    /// bead links also diffuse towards the inflow concentration (a Dirichlet boundary, as the
    /// finite elements' beads); venous bead links do not (an outflow, the finite elements'
    /// natural condition), and roots do not. Each boundary face's amount of a step, `h (F0 +
    /// F1) / 2` of the multirate scheme, counts as inflow where it is positive and as outflow
    /// where it is negative: a field diffusing back into an arterial bead leaves through it. The
    /// sweep books a face's blood, entering at the inflow concentration at the step's end or
    /// leaving at the cell's new value, and its diffusion, from the values at the step's start,
    /// each by its own sign.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy from a CUDA device fails.
    pub fn boundary(&self) -> Result<BoundaryTotals, VoxelError> {
        let (inflow, outflow, continuity) = match &self.backend {
            Backend::Cpu { state, .. } => state.totals(&self.plan),
            Backend::Cuda(state) => state.totals(&self.plan)?,
        };
        Ok(BoundaryTotals {
            inflow,
            outflow,
            continuity,
        })
    }

    /// `f` on the device's threads: the CPU's pool, or the pool it is called in for a CUDA
    /// device.
    fn install<T: Send>(&self, f: impl FnOnce() -> T + Send) -> T {
        match &self.backend {
            Backend::Cpu { pool, .. } => pool.install(f),
            Backend::Cuda(_) => f(),
        }
    }
}

/// Calls `step(t, h)` for each base step from `start` to `t_end` in steps of `dt`, and the rest
/// up to it: a rest of at most a step in one step, a rest of one to two steps in two equal steps.
///
/// Errors: the first error of `step`.
fn base_steps(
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
        if rest <= dt {
            return step(t, rest);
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
