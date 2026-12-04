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

mod cpu;
pub mod levels;
mod plan;

use contracts::{ContractError, Precision};
use rayon::ThreadPool;
use rayon::prelude::*;

use crate::{Device, VoxelError};

pub use plan::{Boundary, InflowTable, TransportPlan};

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
        state: cpu::Cpu,
    },
}

/// A transport of a field over its [`TransportPlan`], advanced in base steps of the plan's step,
/// each over the plan's levels.
///
/// On the CPU the concentrations are doubles and every result is the same bit for bit on any
/// number of threads. The amounts and the boundary totals are sums in double in a fixed order.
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

impl Transport {
    /// The transport of `plan` on `device` at time 0, every cell at the field's initial
    /// concentration. The CPU ([`Device::Cpu`]) runs in double precision whatever `precision`
    /// asks: it is the reference.
    ///
    /// Errors: [`VoxelError::Contract`] for a plan without a step ([`TransportPlan::with_dt`])
    /// and a CPU of 0 threads; [`VoxelError::Solver`] where its pool cannot be built;
    /// [`VoxelError::Cuda`] for a CUDA device, which the transport does not run on yet.
    pub fn new(
        plan: TransportPlan,
        device: &Device,
        precision: Precision,
    ) -> Result<Transport, VoxelError> {
        if plan.dt.is_nan() {
            return Err(VoxelError::Contract(ContractError::Invalid(
                "the transport's plan has no step yet: give it one with TransportPlan::with_dt"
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
                let state = cpu::Cpu::new(&plan);
                Backend::Cpu { pool, state }
            }
            Device::Cuda(_) => {
                return Err(VoxelError::Cuda(format!(
                    "the transport does not run on a CUDA device yet (asked in {precision:?} \
                     precision): run it on the CPU"
                )));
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
    /// Errors: [`VoxelError::Contract`] for a `t_end` that is not finite or before the time.
    pub fn advance(&mut self, t_end: f64) -> Result<(), VoxelError> {
        if !(t_end.is_finite() && t_end >= self.time) {
            return Err(VoxelError::Contract(ContractError::Invalid(format!(
                "the transport advances to a finite time not before its time {} s, got {t_end} s",
                self.time
            ))));
        }
        let dt = self.plan.dt;
        let start = self.time;
        let plan = &self.plan;
        match &mut self.backend {
            Backend::Cpu { pool, state } => pool.install(|| {
                let mut step = |t: f64, h: f64| {
                    state.step(plan, t, h);
                    self.steps += 1;
                    self.longest = self.longest.max(h);
                };
                let mut k = 0u64;
                loop {
                    let t = start + k as f64 * dt;
                    let rest = t_end - t;
                    if rest <= 0.0 {
                        break;
                    }
                    if rest <= dt {
                        step(t, rest);
                        break;
                    }
                    if rest < 2.0 * dt {
                        // Halves below `dt`: `rest / 2` is exact.
                        let half = 0.5 * rest;
                        step(t, half);
                        step(t + half, half);
                        break;
                    }
                    step(t, dt);
                    k += 1;
                }
            }),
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

    /// The longest base step taken since time 0 in s, at most the plan's step; 0 before the
    /// first.
    pub fn longest_step(&self) -> f64 {
        self.longest
    }

    /// The plan.
    pub fn plan(&self) -> &TransportPlan {
        &self.plan
    }

    /// The concentration of each voxel's blood in mM ([`crate::Grid::index`] order), NaN outside
    /// the blood compartment (a bead voxel, a voxel without tissue).
    pub fn tissue(&self) -> Vec<f32> {
        let u = self.state();
        let plan = &self.plan;
        self.install(|| {
            (plan.voxel_cell.par_iter())
                .map(|&c| {
                    if c == plan::NONE {
                        f32::NAN
                    } else {
                        u[c as usize] as f32
                    }
                })
                .collect()
        })
    }

    /// The concentration of each node's lumen in mM, in the order of the graph's nodes.
    pub fn nodes(&self) -> Vec<f32> {
        let u = self.state();
        u[self.plan.tissue_cells..]
            .iter()
            .map(|&u| u as f32)
            .collect()
    }

    /// The concentration of each cell in mM, in double: the tissue cells, then the nodes
    /// ([`TransportPlan::cells`]).
    pub fn state(&self) -> Vec<f64> {
        match &self.backend {
            Backend::Cpu { state, .. } => state.u.clone(),
        }
    }

    /// Sets the concentration of each cell to `values` in mM, in the order of
    /// [`Transport::state`].
    ///
    /// Errors: [`VoxelError::Contract`] for a length other than the cells' and a value that is
    /// not finite and `>= 0`.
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
        }
        Ok(())
    }

    /// The amounts in the tissue's blood and in the lumen.
    pub fn amounts(&self) -> Amounts {
        let (blood, lumen) = match &self.backend {
            Backend::Cpu { pool, state } => pool.install(|| state.amounts(&self.plan)),
        };
        Amounts { blood, lumen }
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
    /// F1) / 2`, counts as inflow where it is positive and as outflow where it is negative: a
    /// field diffusing back into an arterial bead leaves through it.
    pub fn boundary(&self) -> BoundaryTotals {
        let (inflow, outflow, continuity) = match &self.backend {
            Backend::Cpu { state, .. } => {
                let (inflow, outflow) = state.totals(&self.plan);
                (inflow, outflow, state.continuity())
            }
        };
        BoundaryTotals {
            inflow,
            outflow,
            continuity,
        }
    }

    /// `f` on the device's threads.
    fn install<T: Send>(&self, f: impl FnOnce() -> T + Send) -> T {
        match &self.backend {
            Backend::Cpu { pool, .. } => pool.install(f),
        }
    }
}
