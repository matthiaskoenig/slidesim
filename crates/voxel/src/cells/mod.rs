//! The cells of a voxel run: in every tissue voxel one instance of the study's cell model,
//! coupled to the voxel's blood by Strang splitting, each integrated by the Rosenbrock method
//! Rodas3 of sbmlsim-core's CUDA target, on the device per voxel and on the host as the CPU
//! reference.
//!
//! The tissue cells of a transport (no bead and a tissue fraction above 0) hold a cell each;
//! bead voxels and voxels all lumen hold none, keep no state and exchange nothing. A cell keeps
//! its stored states ([`CellModel::stored`]) and its step between split steps; its coupled
//! species is the voxel's blood, which the transport holds. A split step of the cells
//! ([`Cells::step`]) is [`coupling::couple`] in every tissue voxel.

pub mod coupling;
mod cpu;
pub mod model;

use std::sync::Arc;

use contracts::{ContractError, Precision};

use crate::VoxelError;
use crate::transport::{Blood, Transport};

pub use cpu::CpuCells;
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
    /// The largest `|T / s - 1|` of the projection onto a law over the voxels and the split
    /// steps ([`coupling::couple`]).
    pub projection: f64,
}

/// The cells of a transport, where it runs.
#[derive(Debug)]
pub enum Cells {
    /// On the CPU, in double precision.
    Cpu(CpuCells),
}

/// Errors: [`VoxelError::Contract`] with `message`.
fn invalid(message: String) -> VoxelError {
    VoxelError::Contract(ContractError::Invalid(message))
}

impl Cells {
    /// The cells of the tissue cells of `transport` with the cell model `model` on `threads`
    /// threads in `precision`: each cell's stored states from [`CellModel::initial`] in its
    /// voxel (a species' concentration times its compartment's share of the voxel), its step 0.
    ///
    /// Errors: [`VoxelError::Contract`] for a transport of another field than the model's, 0
    /// threads, and single precision on the CPU, which runs the transport and the cells in
    /// double; [`VoxelError::Cuda`] for a transport on a CUDA device, whose blood the cells do
    /// not take yet; [`VoxelError::Cells`] where the host build of the model fails;
    /// [`VoxelError::Solver`] where the pool cannot be built.
    pub fn new(
        model: Arc<CellModel>,
        transport: &mut Transport,
        threads: usize,
        precision: Precision,
    ) -> Result<Cells, VoxelError> {
        on_the_cpu(transport)?;
        if transport.field() != model.field {
            return Err(invalid(format!(
                "the cell model couples the field '{}', the transport is of the field '{}'",
                model.field,
                transport.field()
            )));
        }
        if threads == 0 {
            return Err(invalid(
                "the cells on the CPU need at least 1 thread, got 0 threads".into(),
            ));
        }
        if precision != Precision::Double {
            return Err(invalid(format!(
                "the cells on the CPU run in double precision, as the transport, got {precision:?}"
            )));
        }
        let Blood::Cpu { plan, .. } = transport.blood();
        Ok(Cells::Cpu(CpuCells::new(model, Arc::clone(plan), threads)?))
    }

    /// The split step of every cell from `t0` s to `t1` s, exchanging with the blood of
    /// `transport` ([`coupling::couple`] per tissue voxel).
    ///
    /// Errors: [`VoxelError::Contract`] for a transport other than the cells', and an interval
    /// which is not finite or ends before it starts; [`VoxelError::Cuda`] for a transport on a
    /// CUDA device; [`VoxelError::CellStep`] where the cell model of a voxel fails, naming the
    /// voxel, the interval and the reason (on the CPU the lowest failing voxel);
    /// [`VoxelError::Solver`] where the integrator ends with a status it does not define. After
    /// a `CellStep` or `Solver` error the cells and the transport's blood are left partly
    /// stepped: the run cannot continue from them.
    pub fn step(&mut self, transport: &mut Transport, t0: f64, t1: f64) -> Result<(), VoxelError> {
        on_the_cpu(transport)?;
        if !(t0.is_finite() && t1.is_finite() && t1 >= t0) {
            return Err(invalid(format!(
                "a split step of the cells runs from a time to a later one, got {t0} s to {t1} s"
            )));
        }
        let Cells::Cpu(cells) = self;
        let Blood::Cpu { u, plan } = transport.blood();
        if !Arc::ptr_eq(plan, cells.plan()) {
            return Err(invalid(
                "the cells step with the blood of the transport they were made for".into(),
            ));
        }
        cells.step(u, t0, t1)
    }

    /// The amounts in the cells ([`CellAmounts`]).
    ///
    /// Errors: none on the CPU.
    pub fn amounts(&self) -> Result<CellAmounts, VoxelError> {
        let Cells::Cpu(cells) = self;
        Ok(cells.amounts())
    }

    /// Per stored state ([`CellModel::stored`]) its concentration in its compartment per voxel
    /// ([`crate::Grid::index`] order): a species' amount over its compartment's share of the
    /// voxel (or its fixed size), another state's value; NaN in a voxel without a cell.
    ///
    /// Errors: none on the CPU.
    pub fn states(&self) -> Result<Vec<Vec<f32>>, VoxelError> {
        let Cells::Cpu(cells) = self;
        Ok(cells.states())
    }

    /// The counts of the split steps so far.
    pub fn stats(&self) -> CellStats {
        let Cells::Cpu(cells) = self;
        cells.stats()
    }
}

/// Errors: [`VoxelError::Cuda`] for a transport on a CUDA device.
fn on_the_cpu(transport: &Transport) -> Result<(), VoxelError> {
    match transport.plan() {
        Some(_) => Ok(()),
        None => Err(VoxelError::Cuda(
            "the cells take the blood of a transport on the CPU only".into(),
        )),
    }
}
