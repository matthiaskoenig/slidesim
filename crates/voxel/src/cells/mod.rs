//! The cells of a voxel run: in every tissue voxel one instance of the study's cell model,
//! coupled to the voxel's blood by Strang splitting, each integrated by the Rosenbrock method
//! Rodas3 of sbmlsim-core's CUDA target, on the device per voxel and on the host as the CPU
//! reference.
//!
//! The tissue cells of a transport (not held and a tissue fraction above 0) hold a cell each;
//! held voxels and voxels all lumen hold none, keep no state and exchange nothing. A cell keeps
//! its stored states ([`CellModel::stored`]) and its step between split steps; its linked
//! species are the voxel's amounts of the linked fields in their phases, the blood or the bile,
//! which the transports of the fields hold. A split step of the cells ([`Cells::step`]) is
//! [`coupling::couple`] in every tissue voxel: on the CPU in blocks of cells on a pool of
//! threads, in double ([`CpuCells`]); on a CUDA device one thread per cell, in the precision of
//! the transports ([`DeviceCells`]), in double within 1e-10 of the CPU, for any number of links
//! of the blood and the bile.
//!
//! The model's compartments are the voxel's phases in units of the voxel's volume `h^3`: the
//! blood `phi t`, the hepatocytes `(1 - phi - beta) t` and the bile `beta t` of the tissue
//! fraction `t` ([`PhaseShares`]), a compartment of a fixed size its litres over the voxel's
//! (`h^3` [`LITRES_PER_UM3`]). Every rate of the model is homogeneous of degree 1 in its
//! compartments' sizes and amounts ([`CellModel::load`] refuses another), so its concentrations
//! are those of its compartments in litres, `phi t h^3 LITRES_PER_UM3` L and so on, and its
//! amounts times `h^3 LITRES_PER_UM3` are mmol ([`physical`]). `cells.atol` is a concentration
//! ([`CellModel::integration_atol`]), so the error control does not depend on the voxel's size.
//! The study's parameters are numbers, or on lobules tables over the zonation which each cell
//! takes at its voxel's zonation ([`CellParameterValue`]), computed once as the cells are made.

pub mod coupling;
mod cpu;
mod gpu;
pub mod model;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use contracts::{ContractError, Phase, Precision};

use crate::VoxelError;
use crate::transport::device_plan::FlowsIn;
use crate::transport::{DeviceBlood, Transport, TransportPlan};

pub use cpu::CpuCells;
pub(crate) use cpu::{coupled, coupled_terms};
pub use gpu::{DeviceCells, kernels_local_bytes};
pub use model::{
    CELL_MAX_STEPS, CellCompartment, CellInitial, CellLaw, CellLink, CellModel, CellParameterValue,
    ModelInfo, ParameterInfo, SpeciesInfo,
};

/// The largest concentration of a field of the bile phase the cells feed, as a multiple of the
/// largest of the other fields of its law (their initial and inflow concentrations), for the
/// scale of the bile's fixed-point amounts in single precision, set when the cells are made
/// ([`Cells::new`]): no initial or inflow value bounds the bile, whose agent the cells
/// concentrate from the blood.
///
/// Measured: the shipped gadoxetate study of set 10 with the bile phase (0.5 mM at A_root and
/// P_root for 1800 s, single precision, 2026-12-08: 200 um on an RTX 4090 and 100 um on an A100)
/// holds 27.2 mM in the bile at its end, 54 times the blood's 0.5 mM, still rising by about
/// 0.011 mM/s; 128 times holds 2.4 times that, the same infusion for about twice as long. The
/// scale keeps every amount, sum and step's amount within 2^61 at `c_max` everywhere, and its
/// overflow word trips at 2^62 ([`Transport::check_fixed_point`]), so past this bound a run fails
/// naming the field rather than going on with wrong values; a cell or a part of the sums holds a
/// small share of the field's storage, so the bound is far from reached before then. The cost
/// is the resolution of the bile's fixed point: 6 bits against the 1 mM a field with no initial
/// and inflow concentration takes, with a 0.5 mM blood.
pub const BILE_ENRICHMENT: f64 = 128.0;

/// For the tests, the bits of the largest concentration of the bile the cells feed in mM in
/// place of [`BILE_ENRICHMENT`]'s ([`crate::testing::bound_the_bile`]); 0 for none.
pub(crate) static BILE_BOUND: AtomicU64 = AtomicU64::new(0);

/// The amounts in the cells, in mM um^3 (times [`LITRES_PER_UM3`] in mmol, [`physical`]), each a
/// sum over the voxels per fixed brick of the grid ([`crate::reduce::grid_sum`] of
/// [`crate::reduce::Neumaier`]) times the voxel volume `H`: the model's amounts are in units of
/// the voxel's volume.
#[derive(Debug, Clone, PartialEq)]
pub struct CellAmounts {
    /// Per species state the cells store ([`CellModel::stored`], [`CellModel::species`]), in
    /// their order, `H sum_v y_k`: the species' amount in the cells. A stored state which is no
    /// species (a time the model counts) has none.
    pub states: Vec<f64>,
    /// Per closing link ([`CellModel::closes`]), in the order of the links, its field's amount in
    /// the cells, `H sum_v sum_{k in law, k not linked} (w_k / w_closing) y_k` over its law: with
    /// the closing field's amount and every other linked field's of the law
    /// ([`CellModel::link_weight`] times its amount), the amount of the law the cells conserve.
    pub coupled: Vec<f64>,
    /// Per link in no law ([`CellLink::law`]), in the order of the links, the amount the cells
    /// gave its field since time 0 (below 0 where they took): the sum over the split steps of the
    /// change of the field's amount in each voxel over the cells' step, `S u' - S u`, each split
    /// step's per fixed brick of the grid (on a CUDA device in single precision of the units
    /// its fixed-point amount took, over its scale). The field's balance counts it: no law of the
    /// model keeps what the cells take of it.
    pub exchanged: Vec<f64>,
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
    /// On the CPU, in double precision: boxed, its arrays' handles far larger than a device's
    /// handle.
    Cpu(Box<CpuCells>),
    /// On a CUDA device, in the precision of the transport's flows.
    Cuda(DeviceCells),
}

/// Errors: [`VoxelError::Contract`] with `message`.
fn invalid(message: String) -> VoxelError {
    VoxelError::Contract(ContractError::Invalid(message))
}

impl Cells {
    /// The cells of the tissue cells of the transports `transports` of the fields the model
    /// links, one per linked field in any order (each found by its field's id), with the cell
    /// model `model` in `precision`, where the transports run (on the CPU on `threads` threads,
    /// on a CUDA device in the precision of their flows), the bile `bile_share` of the tissue
    /// (`bile.fraction` of the study, 0 without its `bile`) and the blood the porosity of the
    /// fields of the blood phase ([`PhaseShares`]): each cell's stored states from
    /// [`CellModel::initial`] in its voxel (a species' concentration times its compartment's
    /// size, [`size`]), its step 0; each cell's values of the mapped parameters
    /// ([`CellModel::mapped_at`]) at the value of the map `map` (one per voxel of the transports'
    /// grid, [`crate::Grid::index`] order: the lobules' zonation) in its voxel, which a model
    /// without mapped parameters does not read. In single precision on a CUDA device each linked
    /// field which does not close its law first takes the scale of its fixed-point amounts for
    /// what the cells feed it (`scale_fed_fields`).
    ///
    /// Errors: [`VoxelError::Contract`] for a transport of a field the model does not link, two
    /// of one field, none of a linked field, fields of the blood phase of different porosities,
    /// one of the bile phase of another porosity than `bile_share`, transports on more than one
    /// device or precision or of other tissue cells, on a CUDA device the fields of a phase on
    /// more than one flows (a run builds one per phase), a bile share which is not finite or not in
    /// `[0, 1)`, a bile share above 0 which leaves the hepatocytes nothing (`phi + beta >= 1`), a
    /// model with a bile compartment (`cells.volumes.bile`) and a bile share of 0, 0 threads on
    /// the CPU, single precision on the CPU (which runs the transport and the cells in double)
    /// and on a CUDA device another precision than the flows', a model with mapped parameters
    /// and no map, and a map of another number of values than the grid's voxels;
    /// [`VoxelError::Cells`] where the
    /// host build of the model fails, and on a device for a constant of the model which is not
    /// finite;
    /// [`VoxelError::Solver`] where the pool cannot be built; [`VoxelError::Memory`] where the
    /// cells do not fit the device's free memory ([`crate::cuda::memory::cells_bytes`]), checked
    /// before they allocate; [`VoxelError::Cuda`] where NVRTC or the driver fail.
    pub fn new(
        model: Arc<CellModel>,
        transports: &mut [&mut Transport],
        bile_share: f64,
        threads: usize,
        precision: Precision,
        map: Option<&[f32]>,
    ) -> Result<Cells, VoxelError> {
        let order = link_order(&model, transports)?;
        let voxels = transports[order[0]].voxels();
        let map = check_map(&model, map, voxels)?;
        let porosity = |l: usize| -> f64 {
            let transport = &transports[order[l]];
            match (transport.cpu_plan(), transport.device_blood()) {
                (Some(plan), _) => plan.porosity,
                (None, Some((blood, _))) => blood.porosity,
                (None, None) => unreachable!("a transport is on the CPU or on a device"),
            }
        };
        let blood: Vec<usize> = model.phase_links(Phase::Blood).map(|(l, _)| l).collect();
        let first = *blood
            .first()
            .expect("the model links a field of the blood phase");
        let phi = porosity(first);
        if let Some(&l) = blood.iter().find(|&&l| porosity(l) != phi) {
            return Err(invalid(format!(
                "the cells' blood compartment is one share of the tissue, and the fields of the \
                 blood phase they link give two: '{}' porosity {phi}, '{}' porosity {}",
                model.links[first].field,
                model.links[l].field,
                porosity(l)
            )));
        }
        for (l, link) in model.phase_links(Phase::Bile) {
            let p = porosity(l);
            if p != bile_share {
                return Err(invalid(format!(
                    "the bile's field '{}' has the porosity {p}, not the bile's share of the \
                     tissue {bile_share}",
                    link.field
                )));
            }
        }
        let shares = PhaseShares {
            blood: phi,
            bile: bile_share,
        };
        check_shares(&model, shares)?;
        let on_cpu: Vec<Option<Arc<TransportPlan>>> = (order.iter())
            .map(|&t| transports[t].cpu_plan().cloned())
            .collect();
        if on_cpu.iter().all(Option::is_some) {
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
            let plans = on_cpu.into_iter().flatten().collect();
            let cells = CpuCells::new(model, plans, shares, threads, map)?;
            return Ok(Cells::Cpu(Box::new(cells)));
        }
        if on_cpu.iter().any(Option::is_some) {
            return Err(other_device());
        }
        let first = order[blood[0]];
        let (first_field, _) = transports[first]
            .device_blood()
            .expect("a transport on a device");
        let theirs = if first_field.single {
            Precision::Single
        } else {
            Precision::Double
        };
        if precision != theirs {
            return Err(invalid(format!(
                "the cells on a CUDA device run in the precision of the transport, {theirs:?}, \
                 got {precision:?}"
            )));
        }
        let fields_of = |transports: &[&mut Transport]| -> Vec<(DeviceBlood, FlowsIn)> {
            (order.iter())
                .map(|&t| {
                    let (field, flows) =
                        (transports[t].device_blood()).expect("a transport on a device");
                    (field, flows.clone())
                })
                .collect()
        };
        // Every refusal before the fed fields' scales change their transports.
        let fields = fields_of(transports);
        let checked = DeviceCells::check(&model, &as_device_fields(&fields))?;
        scale_fed_fields(&model, &order, transports)?;
        let fields = fields_of(transports);
        Ok(Cells::Cuda(DeviceCells::new(
            model,
            &as_device_fields(&fields),
            shares,
            map,
            checked,
        )?))
    }

    /// The split step of every cell from `t0` s to `t1` s, exchanging with the fields of
    /// `transports`, the transports the cells were made for in any order ([`coupling::couple`]
    /// per tissue voxel); on a CUDA device after the steps of the transports queued, its counts
    /// read back.
    ///
    /// Errors: [`VoxelError::Contract`] for transports other than the cells' (one of a field the
    /// model does not link, none of a linked field, or another transport of a linked field), an
    /// interval which is not finite or ends before it starts, and on a CUDA device a second split
    /// step before a step of a transport, which folds what the cells exchanged into its totals
    /// (its slots hold one launch's); [`VoxelError::CellStep`] where the cell model of a voxel
    /// fails, naming the voxel, the interval and the reason (on the CPU the lowest failing
    /// voxel, on a CUDA device the voxel of the lowest failing slot, in the order of the sweep:
    /// the two may name different voxels where several fail); [`VoxelError::Solver`] where the
    /// integrator ends with a status it does not define; [`VoxelError::Cuda`] where a launch or
    /// a copy fails. After a `CellStep` or `Solver` error the cells and the transports' fields
    /// are left partly stepped: the run cannot continue from them.
    pub fn step(
        &mut self,
        transports: &mut [&mut Transport],
        t0: f64,
        t1: f64,
    ) -> Result<(), VoxelError> {
        if !(t0.is_finite() && t1.is_finite() && t1 >= t0) {
            return Err(invalid(format!(
                "a split step of the cells runs from a time to a later one, got {t0} s to {t1} s"
            )));
        }
        let order = link_order(self.model(), transports).map_err(|_| other_transport())?;
        match self {
            Cells::Cpu(cells) => {
                let mut fields: Vec<Option<&mut [f64]>> = Vec::new();
                fields.resize_with(order.len(), || None);
                for (l, &t) in order.iter().enumerate() {
                    if !(transports[t].cpu_plan())
                        .is_some_and(|p| Arc::ptr_eq(p, &cells.plans()[l]))
                    {
                        return Err(other_transport());
                    }
                }
                for (t, transport) in transports.iter_mut().enumerate() {
                    let l = order.iter().position(|&o| o == t).expect("a linked field");
                    let Some(u) = transport.tissue_mut() else {
                        return Err(other_transport());
                    };
                    fields[l] = Some(u);
                }
                cells.step(fields.into_iter().flatten().collect(), t0, t1)
            }
            Cells::Cuda(cells) => {
                let fields = (order.iter())
                    .map(|&t| {
                        let (field, flows) = transports[t].device_blood()?;
                        Some((field, flows.clone()))
                    })
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(other_transport)?;
                let fields = as_device_fields(&fields);
                if !cells.takes(&fields) {
                    return Err(other_transport());
                }
                // Once per step of each transport, which folds what the cells exchange; a
                // transport refused above stays as it was.
                for transport in transports.iter_mut() {
                    transport.open_exchange()?;
                }
                cells.step(&fields, t0, t1)
            }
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
    /// ([`crate::Grid::index`] order): a species' amount over its compartment's size ([`size`]),
    /// another state's value; NaN in a voxel without a cell. Every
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

    /// Per mapped parameter ([`CellModel::mapped_at`], in their order) its value per voxel
    /// ([`crate::Grid::index`] order) as the cells read it, in double (on a CUDA device in
    /// single precision the `float` widened); NaN in a voxel without a cell. None for a model
    /// without mapped parameters.
    ///
    /// Errors: none on the CPU; [`VoxelError::Cuda`] where a copy fails.
    ///
    /// For the tests alone (the values per voxel against the map, across devices), not part of
    /// the crate's API.
    #[doc(hidden)]
    pub fn mapped_values(&self) -> Result<Vec<Vec<f64>>, VoxelError> {
        match self {
            Cells::Cpu(cells) => Ok(cells.mapped_values()),
            Cells::Cuda(cells) => cells.mapped_values(),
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

/// The map `map` of the cells of `model` on a grid of `voxels` voxels: `None` for a model
/// without mapped parameters ([`CellParameterValue::Mapped`]), which reads none, else `map`.
///
/// Errors: [`VoxelError::Contract`] for a model with mapped parameters and no map, naming them,
/// and for a map of another number of values than `voxels`.
pub(super) fn check_map<'a>(
    model: &CellModel,
    map: Option<&'a [f32]>,
    voxels: usize,
) -> Result<Option<&'a [f32]>, VoxelError> {
    if let Some(map) = map
        && map.len() != voxels
    {
        return Err(invalid(format!(
            "the cells take the map's value in every voxel of the grid, got {} values for {voxels} \
             voxels",
            map.len()
        )));
    }
    if model.mapped_count() == 0 {
        return Ok(None);
    }
    let Some(map) = map else {
        let ids = (model.parameters.iter().zip(model.parameter_ids()))
            .filter(|(p, _)| p.is_mapped())
            .map(|(_, id)| format!("'{id}'"))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(invalid(format!(
            "the cells' parameters {ids} are tables over a map: the cells take its value in every \
             voxel of the grid, got none"
        )));
    };
    Ok(Some(map))
}

/// Checks the phases `shares` of the cells of `model`: a bile share finite and in `[0, 1)`, one
/// above 0 leaving the hepatocytes a share above 0, and one above 0 where the model has a bile
/// compartment, which it sizes.
///
/// Errors: [`VoxelError::Contract`] naming the shares.
fn check_shares(model: &CellModel, shares: PhaseShares) -> Result<(), VoxelError> {
    let PhaseShares { blood, bile } = shares;
    if !(bile.is_finite() && (0.0..1.0).contains(&bile)) {
        return Err(invalid(format!(
            "the bile's share of the tissue must be in [0, 1), got {bile}"
        )));
    }
    if bile > 0.0 && shares.cells() <= 0.0 {
        return Err(invalid(format!(
            "the blood's share {blood} and the bile's {bile} leave the hepatocytes no share of \
             the tissue: their sum must be below 1"
        )));
    }
    if model.bile && bile == 0.0 {
        return Err(invalid(format!(
            "the cell model's bile compartment '{}' (cells.volumes.bile) is the bile's share of \
             the tissue, and the cells have none (a study without bile)",
            model.source.parameter_ids[2]
        )));
    }
    Ok(())
}

/// The linked fields `fields` (each a transport's field and its flows) as the cells on a device
/// take them ([`gpu::DeviceField`]).
fn as_device_fields(fields: &[(DeviceBlood, FlowsIn)]) -> Vec<gpu::DeviceField<'_>> {
    (fields.iter())
        .map(|(field, flows)| (*field, flows))
        .collect()
}

/// The error of a step with transports other than the cells'.
fn other_transport() -> VoxelError {
    invalid("the cells step with the fields of the transports they were made for".into())
}

/// The error of linked fields' transports on more than one device: the CPU and a CUDA device,
/// or two CUDA devices.
fn other_device() -> VoxelError {
    invalid("the cells link the fields of transports on one device".into())
}

/// Per link of `model`, in their order, the place among `transports` of its field's transport:
/// one per linked field, found by its field's id.
///
/// Errors: [`VoxelError::Contract`] for a transport of a field the model does not link, two
/// transports of one field and a linked field without one.
fn link_order(model: &CellModel, transports: &[&mut Transport]) -> Result<Vec<usize>, VoxelError> {
    for (t, transport) in transports.iter().enumerate() {
        let field = transport.field();
        if !model.links.iter().any(|l| l.field == field) {
            let linked: Vec<&str> = model.links.iter().map(|l| l.field.as_str()).collect();
            return Err(invalid(format!(
                "the cell model links the fields [{}], got the transport of the field '{field}'",
                linked.join(", ")
            )));
        }
        if transports[..t].iter().any(|o| o.field() == field) {
            return Err(invalid(format!(
                "the cells take one transport per linked field, got two of the field '{field}'"
            )));
        }
    }
    (model.links.iter())
        .map(|link| {
            (transports.iter().position(|t| t.field() == link.field)).ok_or_else(|| {
                invalid(format!(
                    "the cell model links the field '{}': the cells need its transport",
                    link.field
                ))
            })
        })
        .collect()
}

/// In single precision on a CUDA device the scale of the fixed-point amounts of each field the
/// cells feed, before its first step ([`Transport::bound_concentrations`]): each link `l` of
/// `model` which does not close its law takes the largest concentration of its own scale and of
/// the other fields `k` of its law in its units, `c_k |w_k / w_l|` (the law's coefficients), or,
/// where it is in no law, of every other linked field in the units of the state of its law with
/// the least coefficient, `c_k max_m |w_k / w_m|` (`c_k` for a field in no law); `c_k` the
/// field's initial and inflow concentrations, times [`BILE_ENRICHMENT`] in the bile phase. The
/// product `P` of the SPT model takes the scale of its substrate's 5 mM, `P` of a law `2 S + P`
/// that of 10 mM, the bile the scale of 128 times the blood's. A closing field keeps its own.
/// `order` gives the place of each link's transport among `transports`. Nothing in double and on
/// the CPU.
///
/// Errors: those of [`Transport::bound_concentrations`].
pub(crate) fn scale_fed_fields(
    model: &CellModel,
    order: &[usize],
    transports: &mut [&mut Transport],
) -> Result<(), VoxelError> {
    let own: Vec<Option<f64>> = (order.iter())
        .map(|&t| transports[t].concentration_bound())
        .collect();
    let tests = f64::from_bits(BILE_BOUND.load(Ordering::Relaxed));
    for (l, link) in model.links.iter().enumerate() {
        let Some(bound) = own[l] else {
            continue;
        };
        if model.closes(l) {
            continue;
        }
        let others = (model.links.iter().enumerate())
            .filter(|&(k, other)| k != l && (link.law.is_none() || other.law == link.law))
            .filter_map(|(k, other)| {
                let ratio = match link.law {
                    Some(j) => {
                        (law_weight(model, j, other.state) / law_weight(model, j, link.state)).abs()
                    }
                    None => largest_ratio(model, k),
                };
                own[k].map(|c| c * ratio)
            })
            .fold(None, |m: Option<f64>, c| Some(m.map_or(c, |m| m.max(c))));
        let Some(others) = others else {
            continue;
        };
        let c_max = match link.phase {
            Phase::Bile if tests > 0.0 => tests,
            Phase::Bile => bound.max(BILE_ENRICHMENT * others),
            Phase::Blood => bound.max(others),
        };
        transports[order[l]].bound_concentrations(c_max)?;
    }
    Ok(())
}

/// The coefficient of the state `k` in the law `law` of `model`.
///
/// # Panics
///
/// Where `k` is not in the law.
fn law_weight(model: &CellModel, law: usize, k: usize) -> f64 {
    (model.laws[law].states.iter())
        .find(|&&(s, _)| s == k)
        .map(|&(_, w)| w)
        .expect("a state of the law")
}

/// The largest amount of a state of its law one unit of the link `link`'s field becomes,
/// `max_m |w_link / w_m|` over the states `m` of its law (the least coefficient's); 1 for a link
/// in no law.
fn largest_ratio(model: &CellModel, link: usize) -> f64 {
    let Some(j) = model.links[link].law else {
        return 1.0;
    };
    let w = law_weight(model, j, model.links[link].state).abs();
    (model.laws[j].states.iter()).fold(1.0, |r: f64, &(_, m)| r.max(w / m.abs()))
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

/// Litres per um^3, the one conversion of the voxel's volumes (um^3) to the cell model's units
/// (litres, and so mmol for its amounts in mM): a voxel of `h` um holds `h^3 LITRES_PER_UM3` L.
pub const LITRES_PER_UM3: f64 = 1e-15;

/// The shares of a voxel's tissue its phases take: the blood `phi` (the porosity of the cells'
/// field), the bile `beta` (`bile.fraction` of the study, 0 without its `bile`) and the
/// hepatocytes the rest, `1 - phi - beta`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhaseShares {
    /// The blood's share `phi` of the tissue.
    pub blood: f64,
    /// The bile's share `beta` of the tissue, 0 without the study's `bile`.
    pub bile: f64,
}

impl PhaseShares {
    /// The hepatocytes' share of the tissue, `1 - phi - beta`.
    pub fn cells(&self) -> f64 {
        1.0 - self.blood - self.bile
    }

    /// The lesser share above 0 of the blood and the hepatocytes, `min(phi, 1 - phi - beta)`:
    /// the factor which turns `cells.atol`, a concentration, into the integrator's absolute
    /// tolerance of an amount in units of the voxel's volume ([`CellModel::integration_atol`]);
    /// 1 where neither is above 0. The bile's share is left out: far below the others (0.005
    /// against 0.15 at the defaults), it would tighten every state's tolerance by their ratio,
    /// where its states take a concentration tolerance of `cells.atol` times this over `beta`
    /// (3e-8 mM at the defaults, far below the bile's concentrations; the relative tolerance
    /// still binds).
    pub fn least(&self) -> f64 {
        [self.blood, self.cells()]
            .into_iter()
            .filter(|&share| share > 0.0)
            .fold(1.0, f64::min)
    }
}

/// The size of a compartment of `litres` L in units of a voxel of `volume_um3` um^3: its litres
/// over the voxel's, `litres / (h^3 LITRES_PER_UM3)`, the same compartment in every voxel
/// ([`size`], [`CellModel::point`]; the CUDA kernel computes it with the same operations).
pub fn fixed_size(litres: f64, volume_um3: f64) -> f64 {
    litres / (volume_um3 * LITRES_PER_UM3)
}

/// The size of the compartment of the state `k` of `model` in a voxel of the tissue fraction
/// `tissue` and the phases `shares`, `volume_um3` um^3 in all, in units of the voxel's volume
/// (the model's sizes, [`CellModel::point`]): the blood's `phi t`, the hepatocytes' `(1 - phi -
/// beta) t`, the bile's `beta t`, a fixed compartment its litres over the voxel's litres, or 1
/// for a state which is no species. The value of a state over it is its concentration; times
/// the voxel's litres ([`physical`]) it is the compartment's size in litres.
pub fn size(model: &CellModel, shares: PhaseShares, k: usize, tissue: f64, volume_um3: f64) -> f64 {
    match model.compartment[k] {
        CellCompartment::Blood => shares.blood * tissue,
        CellCompartment::Cells => shares.cells() * tissue,
        CellCompartment::Bile => shares.bile * tissue,
        CellCompartment::Fixed(litres) => fixed_size(litres, volume_um3),
        CellCompartment::None => 1.0,
    }
}

/// A value of the cell model in units of the voxel's volume, `volume_um3` um^3, in the model's
/// own units: a compartment's size ([`size`]) in litres, a species' amount in mmol (`value h^3
/// LITRES_PER_UM3`). An amount of the engine in mM um^3 ([`CellAmounts`]) is
/// `physical(amount, 1.0)` mmol.
pub fn physical(value: f64, volume_um3: f64) -> f64 {
    value * (volume_um3 * LITRES_PER_UM3)
}
