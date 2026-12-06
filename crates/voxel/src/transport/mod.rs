//! The transport of a field by the blood: conservative implicit finite volumes through the
//! tissue's blood (a concentration per free voxel) and the trees' lumen (one per vessel node),
//! with the steady flows of the perfusion.
//!
//! The scheme is first-order upwind backward Euler in flux form over the faces of each cell `c`
//! with its storage `S_c` ([`TransportPlan`]): `S_c (u_c' - u_c) = dt sum_in Q_f (u_up' -
//! u_c') + dt sum_f D_f (u_nb - u_c)`, the blood entering at a boundary at its inflow
//! concentration at the step's end. Each face's flux is taken from one cell and added to the
//! other, so the amount changes only through the boundary. The advection is implicit and solved
//! exactly by one sweep over the wavefronts of the plan's order ([`SweepOrder`]), each cell after
//! the cells upwind of it: it takes any step. The diffusion is explicit and bounds the step
//! ([`TransportPlan::bound_dt`]): within the bound no concentration goes negative or leaves the
//! range of the initial and the inflow values.
//!
//! The perfusion's flows conserve volume per cell only to its residual: a cell's net outflow,
//! its continuity residual `d_c` ([`TransportPlan::continuity`]), is small but not 0, and in
//! flux form a constant field would drift by `u d_c / S_c`. As finite volume codes do with an
//! imperfectly continuous flux field (OpenFOAM's `- Sp(div(phi), T)`), the scheme compensates
//! it: the cell drops its continuity residual's term at its new value, a constant field stays
//! constant to rounding, and the amount changes through the boundary and by the compensation's
//! integral, which the transport accounts for ([`BoundaryTotals::continuity`]).
//!
//! The CPU runs the sweep in double precision, the reference. A CUDA device runs it a launch per
//! wavefront, the launches of a step captured once into a CUDA graph, its concentrations in
//! `float` or `double`: in double the CPU's bits, in single its values within 1e-5 of them and
//! its balance closed by the cells' registers; the amounts, the boundary's inflow and outflow and
//! the compensation's amount summed in double in a fixed order.

pub(crate) mod gpu;
pub mod order;
pub(crate) mod plan;
mod slots;
mod sweep;
mod wells;

use contracts::{ContractError, Precision};
use rayon::ThreadPool;
use rayon::prelude::*;

use crate::{Device, VoxelError};

pub use order::{OrderTimes, SweepOrder};
pub use plan::{Boundary, DIFFUSION_SAFETY, InflowTable, PlanSizes, TransportPlan, check_step};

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
        state: Box<sweep::Sweep>,
    },
    /// A CUDA device, in the precision asked.
    Cuda(Box<dyn gpu::DeviceTransport>),
}

/// A transport of a field over its [`TransportPlan`], advanced in steps of the plan's step
/// ([`TransportPlan::with_step`]), each one sweep.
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
    /// arrays sized from the plan's sizes and depth and checked against the device's free memory
    /// before any is allocated ([`crate::cuda::memory::sweep_bytes`]).
    ///
    /// Errors: [`VoxelError::Contract`] for a plan without a step ([`TransportPlan::with_step`])
    /// or whose faces are released ([`TransportPlan::faces_released`]) and a CPU of 0 threads;
    /// [`VoxelError::Solver`] where its pool cannot be built; [`VoxelError::Memory`] where the
    /// transport does not fit the CUDA device; [`VoxelError::Capacity`] for more cells, nodes,
    /// boundary faces or well links than its 32-bit indices hold; [`VoxelError::Cuda`] where
    /// NVRTC or the driver fail.
    pub fn new(
        mut plan: TransportPlan,
        device: &Device,
        precision: Precision,
    ) -> Result<Transport, VoxelError> {
        plan.ensure_faces()?;
        if plan.dt.is_nan() {
            return Err(VoxelError::Contract(ContractError::Invalid(
                "the transport's plan has no step yet: give it one with TransportPlan::with_step"
                    .into(),
            )));
        }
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
                let state = Box::new(sweep::Sweep::new(&plan));
                Backend::Cpu { pool, state }
            }
            Device::Cuda(device) => {
                let state: Box<dyn gpu::DeviceTransport> = match precision {
                    Precision::Single => Box::new(gpu::Sweep::<f32>::new(&plan, device)?),
                    Precision::Double => Box::new(gpu::Sweep::<f64>::new(&plan, device)?),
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

    /// Advances the transport to the time `t_end` s, in steps of the plan's step and the rest up
    /// to it: a rest of at most a step in one step, a rest of one to two steps in two equal steps
    /// (no sliver of a step, and no step above the plan's).
    ///
    /// Errors: [`VoxelError::Contract`] for a `t_end` that is not finite or before the time;
    /// [`VoxelError::Cuda`] where a copy or a launch on a CUDA device fails (the time then stays
    /// where it was, the state is undefined).
    pub fn advance(&mut self, t_end: f64) -> Result<(), VoxelError> {
        self.advance_with(t_end, |_, _, _| Ok(()))
    }

    /// [`Transport::advance`], calling `each` after each step with the time it reached in s, the
    /// steps taken since time 0 and a function that waits until the device has run them. On a
    /// CUDA device `each` comes once the step's launches are queued, which the device runs a few
    /// steps behind at most; a caller that reports the wall time a step took waits first (on the
    /// CPU the step has run).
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
                steps_to(start, t_end, dt, |t, h| {
                    state.step(plan, t, h);
                    count(t, h, &|| Ok(()))
                })
            })?,
            Backend::Cuda(state) => steps_to(start, t_end, dt, |t, h| {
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

    /// The number of steps taken since time 0.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// The free device memory in bytes the driver gave up for the graph of the step (its capture,
    /// instantiation and upload), measured as it was built; `None` on the CPU.
    pub fn graph_memory(&self) -> Option<u64> {
        match &self.backend {
            Backend::Cpu { .. } => None,
            Backend::Cuda(state) => Some(state.graph_memory()),
        }
    }

    /// The longest step taken since time 0 in s, at most the plan's step; 0 before the first.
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
            Backend::Cpu { state, .. } => &state.u,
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
            Backend::Cpu { state, .. } => &state.u,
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
            Backend::Cpu { state, .. } => Ok(state.u.clone()),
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
            Backend::Cpu { state, .. } => state.u.copy_from_slice(values),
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
    /// natural condition), and roots do not. The sweep books a face's blood, entering at the
    /// inflow concentration at the step's end or leaving at the cell's new value, and its
    /// diffusion, from the values at the step's start, each by its own sign: a field diffusing
    /// back into an arterial bead leaves through it.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy from a CUDA device fails.
    pub fn boundary(&self) -> Result<BoundaryTotals, VoxelError> {
        let (inflow, outflow, continuity) = match &self.backend {
            Backend::Cpu { state, .. } => {
                let (inflow, outflow) = state.totals(&self.plan);
                (inflow, outflow, state.continuity())
            }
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
