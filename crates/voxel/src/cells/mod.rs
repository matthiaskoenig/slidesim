//! The cells of a voxel run: in every tissue voxel one instance of the study's cell model,
//! coupled to the voxel's blood by Strang splitting, each integrated by the Rosenbrock method
//! Rodas3 of sbmlsim-core's CUDA target, on the device per voxel and on the host as the CPU
//! reference.
//!
//! The tissue cells of a transport (no bead and a tissue fraction above 0) hold a cell each;
//! bead voxels and voxels all lumen hold none, keep no state and exchange nothing. A cell keeps
//! its stored states ([`CellModel::stored`]) and its step between split steps; its coupled
//! species is the voxel's blood, which the transport holds. A split step of the cells
//! ([`Cells::step`]) is [`coupling::couple`] in every tissue voxel: on the CPU in blocks of
//! cells on a pool of threads, in double ([`CpuCells`]); on a CUDA device one thread per cell,
//! in the precision of the transport ([`DeviceCells`]), in double within 1e-10 of the CPU.

pub mod coupling;
mod cpu;
mod gpu;
pub mod model;

use std::sync::Arc;

use contracts::{ContractError, Precision};

use crate::VoxelError;
use crate::transport::{Blood, Transport};

pub use cpu::CpuCells;
pub(crate) use cpu::{coupled, coupled_terms};
pub use gpu::DeviceCells;
pub use model::{CELL_MAX_STEPS, CellCompartment, CellInitial, CellModel};

/// The amounts in the cells, in mM um^3, each a sum over the voxels per fixed brick of the grid
/// ([`crate::reduce::grid_sum`] of [`crate::reduce::Neumaier`]) times the voxel volume `H`.
#[derive(Debug, Clone, PartialEq)]
pub struct CellAmounts {
    /// Per species state the cells store ([`CellModel::stored`], [`CellModel::species`]), in
    /// their order, `H sum_v y_k`: the species' amount in the cells. A stored state which is no
    /// species (a time the model counts) has none.
    pub states: Vec<f64>,
    /// The coupled field's amount in the cells, `H sum_v sum_{k in law, k != link} (w_k /
    /// w_link) y_k` over the conservation law of the coupled species ([`CellModel::law`]): with
    /// the blood's, the field's amount the cells conserve.
    pub coupled: f64,
}

/// The counts of the cells' split steps so far.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CellStats {
    /// The split steps.
    pub split_steps: u64,
    /// The accepted step attempts of every voxel.
    pub accepted: u64,
    /// The rejected step attempts of every voxel.
    pub rejected: u64,
    /// The largest move of the projection onto a law, `|T - s| / max(T, atol sum_k |w_k|)`, over
    /// the voxels and the split steps ([`coupling::couple`]).
    pub projection: f64,
}

/// What [`Cells::each_state`] hands each state's values to: the state's place among the stored
/// states and its concentration per voxel.
pub type EachState<'a> = dyn FnMut(usize, Vec<f32>) -> Result<(), VoxelError> + 'a;

/// The cells of a transport, where it runs.
#[derive(Debug)]
pub enum Cells {
    /// On the CPU, in double precision.
    Cpu(CpuCells),
    /// On a CUDA device, in the precision of the transport's flows.
    Cuda(DeviceCells),
}

/// Errors: [`VoxelError::Contract`] with `message`.
fn invalid(message: String) -> VoxelError {
    VoxelError::Contract(ContractError::Invalid(message))
}

impl Cells {
    /// The cells of the tissue cells of `transport` with the cell model `model` in `precision`,
    /// where the transport runs (on the CPU on `threads` threads, on a CUDA device in the
    /// precision of its flows): each cell's stored states from [`CellModel::initial`] in its
    /// voxel (a species' concentration times its compartment's share of the voxel), its step 0.
    ///
    /// Errors: [`VoxelError::Contract`] for a transport of another field than the model's, 0
    /// threads on the CPU, single precision on the CPU (which runs the transport and the cells in
    /// double) and on a CUDA device another precision than the flows'; [`VoxelError::Cells`]
    /// where the host build of the model fails or a constant of the model is not finite (on a
    /// device); [`VoxelError::Solver`] where the pool cannot be built; [`VoxelError::Memory`]
    /// where the cells do not fit the device's free memory
    /// ([`crate::cuda::memory::cells_bytes`]), checked before they allocate; [`VoxelError::Cuda`]
    /// where NVRTC or the driver fail.
    pub fn new(
        model: Arc<CellModel>,
        transport: &mut Transport,
        threads: usize,
        precision: Precision,
    ) -> Result<Cells, VoxelError> {
        if transport.field() != model.field {
            return Err(invalid(format!(
                "the cell model couples the field '{}', the transport is of the field '{}'",
                model.field,
                transport.field()
            )));
        }
        match transport.blood() {
            Blood::Cpu { plan, .. } => {
                if threads == 0 {
                    return Err(invalid(
                        "the cells on the CPU need at least 1 thread, got 0 threads".into(),
                    ));
                }
                if precision != Precision::Double {
                    return Err(invalid(format!(
                        "the cells on the CPU run in double precision, as the transport, got \
                         {precision:?}"
                    )));
                }
                Ok(Cells::Cpu(CpuCells::new(model, Arc::clone(plan), threads)?))
            }
            Blood::Cuda { blood, flows } => {
                let theirs = if blood.single {
                    Precision::Single
                } else {
                    Precision::Double
                };
                if precision != theirs {
                    return Err(invalid(format!(
                        "the cells on a CUDA device run in the precision of the transport, \
                         {theirs:?}, got {precision:?}"
                    )));
                }
                Ok(Cells::Cuda(DeviceCells::new(model, &blood, flows)?))
            }
        }
    }

    /// The split step of every cell from `t0` s to `t1` s, exchanging with the blood of
    /// `transport` ([`coupling::couple`] per tissue voxel); on a CUDA device after the steps of
    /// the transport queued, its counts read back.
    ///
    /// Errors: [`VoxelError::Contract`] for a transport other than the cells', and an interval
    /// which is not finite or ends before it starts; [`VoxelError::CellStep`] where the cell
    /// model of a voxel fails, naming the voxel, the interval and the reason (on the CPU the
    /// lowest failing voxel, on a CUDA device the voxel of the lowest failing slot, in the order
    /// of the sweep: the two may name different voxels where several fail);
    /// [`VoxelError::Solver`] where the integrator ends with a status it does not define;
    /// [`VoxelError::Cuda`] where a launch or a copy fails. After a `CellStep` or `Solver` error
    /// the cells and the transport's blood are left partly stepped: the run cannot continue
    /// from them.
    pub fn step(&mut self, transport: &mut Transport, t0: f64, t1: f64) -> Result<(), VoxelError> {
        if !(t0.is_finite() && t1.is_finite() && t1 >= t0) {
            return Err(invalid(format!(
                "a split step of the cells runs from a time to a later one, got {t0} s to {t1} s"
            )));
        }
        match (self, transport.blood()) {
            (Cells::Cpu(cells), Blood::Cpu { u, plan }) => {
                if !Arc::ptr_eq(plan, cells.plan()) {
                    return Err(other_transport());
                }
                cells.step(u, t0, t1)
            }
            (Cells::Cuda(cells), Blood::Cuda { blood, flows }) => cells.step(&blood, flows, t0, t1),
            _ => Err(other_transport()),
        }
    }

    /// The amounts in the cells ([`CellAmounts`]).
    ///
    /// Errors: none on the CPU; [`VoxelError::Cuda`] where a launch or a copy fails.
    pub fn amounts(&self) -> Result<CellAmounts, VoxelError> {
        match self {
            Cells::Cpu(cells) => Ok(cells.amounts()),
            Cells::Cuda(cells) => cells.amounts(),
        }
    }

    /// Per stored state ([`CellModel::stored`]) its concentration in its compartment per voxel
    /// ([`crate::Grid::index`] order): a species' amount over its compartment's share of the
    /// voxel (or its fixed size), another state's value; NaN in a voxel without a cell. Every
    /// state at once ([`Cells::each_state`] holds one at a time).
    ///
    /// Errors: none on the CPU; [`VoxelError::Cuda`] where a copy fails.
    ///
    /// For the tests alone (the cells' states compared across devices and with references), not
    /// part of the crate's API: a run writes the states through [`Cells::each_state`] on the CPU
    /// and the device's images on a CUDA device.
    #[doc(hidden)]
    pub fn states(&self) -> Result<Vec<Vec<f32>>, VoxelError> {
        let all: Vec<usize> = (0..self.model().stored.len()).collect();
        let mut states = Vec::with_capacity(all.len());
        self.each_state(&all, &mut |_, values| {
            states.push(values);
            Ok(())
        })?;
        Ok(states)
    }

    /// The concentration per voxel of each stored state of `states` (places among
    /// [`CellModel::stored`]) as [`Cells::states`] gives it, handed to `each` with its place one
    /// state after the other in the order of `states`, so the host holds one state's values at a
    /// time (on a CUDA device each state copied from it in turn).
    ///
    /// Errors: those of `each`; [`VoxelError::Cuda`] where a copy from a CUDA device fails.
    pub fn each_state(&self, states: &[usize], each: &mut EachState<'_>) -> Result<(), VoxelError> {
        match self {
            Cells::Cpu(cells) => cells.each_state(states, each),
            Cells::Cuda(cells) => cells.each_state(states, each),
        }
    }

    /// Per stored state ([`CellModel::stored`]) its value per voxel ([`crate::Grid::index`]
    /// order) in double, as the cells hold it (a species' amount in the model's units, another
    /// state's value; on a CUDA device in single precision the `float` widened); NaN in a voxel
    /// without a cell.
    ///
    /// Errors: none on the CPU; [`VoxelError::Cuda`] where a copy fails.
    ///
    /// For the tests alone (the cells' states as they hold them, against the conservation laws
    /// and the engine), not part of the crate's API.
    #[doc(hidden)]
    pub fn stored(&self) -> Result<Vec<Vec<f64>>, VoxelError> {
        match self {
            Cells::Cpu(cells) => Ok(cells.stored_values()),
            Cells::Cuda(cells) => cells.stored(),
        }
    }

    /// Sets the value of each stored state ([`CellModel::stored`]) per voxel to `values`, as
    /// [`Cells::stored`] gives them, a voxel without a cell left out: a state of the tests'
    /// choosing.
    ///
    /// Errors: [`VoxelError::Contract`] for other than a value per voxel of each stored state,
    /// and on a CUDA device.
    ///
    /// For the tests alone (the observation of a cell state set from outside), not part of the
    /// crate's API.
    #[doc(hidden)]
    pub fn set_stored(&mut self, values: &[Vec<f64>]) -> Result<(), VoxelError> {
        match self {
            Cells::Cpu(cells) => cells.set_stored(values),
            Cells::Cuda(_) => Err(invalid(
                "the tests set the cells' states on the CPU alone".into(),
            )),
        }
    }

    /// The cell model of the cells.
    pub fn model(&self) -> &CellModel {
        match self {
            Cells::Cpu(cells) => cells.model(),
            Cells::Cuda(cells) => cells.model(),
        }
    }

    /// The cells on the CPU, `None` on a CUDA device.
    pub(crate) fn on_cpu(&self) -> Option<&CpuCells> {
        match self {
            Cells::Cpu(cells) => Some(cells),
            Cells::Cuda(_) => None,
        }
    }

    /// The cells on a CUDA device, `None` on the CPU.
    pub(crate) fn on_device(&self) -> Option<&DeviceCells> {
        match self {
            Cells::Cpu(_) => None,
            Cells::Cuda(cells) => Some(cells),
        }
    }

    /// The counts of the split steps so far.
    pub fn stats(&self) -> CellStats {
        match self {
            Cells::Cpu(cells) => cells.stats(),
            Cells::Cuda(cells) => cells.stats(),
        }
    }

    /// On a CUDA device the time in s the device ran the kernels of the split steps and of the
    /// amounts so far, from CUDA events around each launch; `None` on the CPU, whose steps the
    /// caller times by the wall clock.
    pub fn device_time(&self) -> Option<f64> {
        match self {
            Cells::Cpu(_) => None,
            Cells::Cuda(cells) => Some(cells.device_time()),
        }
    }
}

/// Builds the cells of `model` for the device `on` in `precision` ahead of [`Cells::new`], which
/// then finds the build: on the CPU its host build in double ([`CellModel::host_library`],
/// cached by sbmlsim-core), on a CUDA device its program compiled by NVRTC with the coupling
/// (kept by the device, [`crate::CudaDevice::module`]). A run builds them before it reads the
/// vessel set, so a model the compiler refuses stops it before the perfusion.
///
/// Errors: [`VoxelError::Cells`] where the host build fails or a constant of the model is not
/// finite (on a device); [`VoxelError::Cuda`] where NVRTC or the driver fail.
pub(crate) fn build(
    model: &CellModel,
    on: &crate::Device,
    precision: Precision,
) -> Result<(), VoxelError> {
    match on {
        crate::Device::Cpu { .. } => model.host_library(Precision::Double).map(|_| ()),
        crate::Device::Cuda(device) => gpu::module(model, device, precision).map(|_| ()),
    }
}

/// The error of a step with the blood of a transport other than the cells'.
fn other_transport() -> VoxelError {
    invalid("the cells step with the blood of the transport they were made for".into())
}

/// The error of the cell model of the voxel `voxel` of `model` which ended its integration from
/// `t0` s to `t1` s with the status `status` (not 0): [`VoxelError::CellStep`] for its step below
/// `1e-10` of the interval (1) and its step attempts run out (2), [`VoxelError::Solver`] for a
/// status the integrator does not define.
pub(crate) fn failure(
    model: &CellModel,
    voxel: [usize; 3],
    t0: f64,
    t1: f64,
    status: i32,
) -> VoxelError {
    let reason = match status {
        1 => "its step fell below 1e-10 of the interval".to_string(),
        2 => format!("it made {} step attempts", model.max_steps),
        status => {
            return VoxelError::Solver(format!(
                "the integrator of the cell model of voxel {voxel:?} ended between {t0} s and \
                 {t1} s with the status {status}, which it does not define"
            ));
        }
    };
    VoxelError::CellStep {
        voxel,
        t0,
        t1,
        reason,
    }
}

/// The size of the compartment of the state `k` of `model` in a voxel of the tissue fraction `t`
/// of a field of the porosity `porosity`: the voxel's blood or hepatocytes as their share of the
/// voxel, a fixed size, or 1 for a state which is no species.
pub(crate) fn size(model: &CellModel, porosity: f64, k: usize, t: f64) -> f64 {
    match model.compartment[k] {
        CellCompartment::Blood => porosity * t,
        CellCompartment::Cells => (1.0 - porosity) * t,
        CellCompartment::Fixed(size) => size,
        CellCompartment::None => 1.0,
    }
}
