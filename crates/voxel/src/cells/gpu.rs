//! The cells on a CUDA device ([`super::Cells::Cuda`]): the cell of each tissue cell of the
//! blood's flows, one thread per slot, each step [`super::coupling::couple`] operation for
//! operation in the precision of the flows (`kernels/cells.cu`), for any number of links of the
//! blood and the bile.
//!
//! The program of a cell model is its CUDA source ([`CellModel::source`], whose per-point entry
//! the kernel calls in the same translation unit), the model's constants written after it as
//! constant arrays and numbers (the links, the laws, the stored states, their starts and
//! compartments, the parameters, the relative tolerance; each double as the hexadecimal literal
//! of its bits), then `kernels/reduce.cuh` and `kernels/cells.cu`. It is compiled through
//! [`CudaDevice::module`] under the name `cells-<the first 16 hexadecimal digits of the SHA-256 of
//! the program and its defines>` with `-DCELL_POINT=<the per-point entry>`, `-DCELL_N=<states>`,
//! `-DCELL_MAX_STEPS=<CellModel::max_steps>` and `-default-device` (the coupling's loops over the
//! model's `constexpr` tables are lambdas): one module per model, its links, its relative
//! tolerance and its budget of step attempts, the same model once per device. What depends on
//! the run, the shares of the tissue's phases, the voxel's volume and the integrator's absolute
//! tolerance ([`CellModel::integration_atol`]), the kernels take as arguments, and the fields'
//! arrays a table of one [`LinkArg`] per link in device memory, written before each split step.
//!
//! The cells keep per slot (the nodes' unused) their stored states and their step in `REAL`; a
//! split step reads and writes the transports' fields ([`DeviceBlood`]) in place, after the steps
//! queued on the engine's stream, and reads its counts back: the failure (the least slot that
//! failed and its status), the step attempts and the largest projection, integers all; CUDA
//! events around the launches of the split steps and of the amounts time the cells' kernels
//! alone ([`DeviceCells::device_time`]). The fields of the blood phase share the cells' flows, so
//! a cell reads them at its own slot; those of the bile share the bile's flows, whose slot of each
//! of the cells' a map holds (4 bytes per cell). The amounts, and what the cells gave each field
//! in no law in each split step, are summed per fixed brick of the grid on the device and the
//! bricks' sums combined on the host by [`tree_combine`], the CPU's shape ([`crate::reduce`]): in
//! double the CPU's sums of the same values.

use std::sync::{Arc, Mutex};

use cudarc::driver::{CudaEvent, CudaFunction, CudaStream, DeviceRepr, PushKernelArg, sys};
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use contracts::{Phase, Precision};

use super::{
    CellAmounts, CellCompartment, CellInitial, CellModel, CellParameterValue, CellStats, EachState,
    LITRES_PER_UM3, PhaseShares, failure, size,
};
use crate::VoxelError;
use crate::cuda::memory::{
    Buffer, CELL_COUNTS, CELL_LINK_WORDS, Released, cells_bytes, cells_part,
};
use crate::cuda::{CudaDevice, Module, REDUCE, Real, array, cuda_error, linear, literal};
use crate::observe::ImageWeight;
use crate::reduce::{self, Accumulator, LANES, Neumaier, tree_combine};
use crate::transport::device_plan::slot_tissue;
use crate::transport::device_plan::{Flows, FlowsIn, address, download};
use crate::transport::plan::NONE;
use crate::transport::{DeviceBlood, PendingLevels, as_value};

/// The kernels of the cells, after the model's source and constants.
const SOURCE: &str = include_str!("../../kernels/cells.cu");

/// The threads of a block of the kernels `start` and `couple`, whole warps (`couple` reduces its
/// counts across a warp's lanes).
const CELL_THREADS: u32 = 128;

/// The threads of a block of the kernel `amounts`, a warp per brick.
const AMOUNT_THREADS: u32 = 256;

const _: () = assert!(CELL_THREADS.is_multiple_of(32) && AMOUNT_THREADS.is_multiple_of(32));

/// The arguments of the kernels: `cells.cu`'s `Cells`, field for field, every field 8 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct CellsArg {
    slots: u64,
    blood: f64,
    bile: f64,
    volume: f64,
    span: f64,
    atol: f64,
    links: u64,
    gave: u64,
    word: u64,
    y: u64,
    h: u64,
    counts: u64,
    mapped: u64,
}

// The kernels' `Cells` holds 13 fields of 8 bytes.
const _: () = assert!(std::mem::size_of::<CellsArg>() == 13 * 8);

// SAFETY: plain old data of the kernels' `Cells`, field for field.
unsafe impl DeviceRepr for CellsArg {}

/// The field of a link as the kernels read it: `cells.cu`'s `LinkArgs`, field for field, every
/// field 8 bytes, the table of one per link held as their words ([`LINK_WORDS`] per link).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct LinkArg {
    /// The concentrations of the field per slot of its flows.
    u: u64,
    /// The fixed-point amounts (single precision).
    amount: u64,
    /// The fixed point's scale.
    scale: f64,
    /// The transport's slots of the exchange (single precision).
    exchanged: u64,
    /// The transport's overflow word (single precision).
    overflow: u64,
    /// The field's slot of each of the cells' slots, 0 where its flows are the cells'.
    slot: u64,
}

/// The words of a [`LinkArg`] in the table of the links.
const LINK_WORDS: usize = CELL_LINK_WORDS as usize;

impl LinkArg {
    /// The words of the table of the links.
    fn words(&self) -> [u64; LINK_WORDS] {
        [
            self.u,
            self.amount,
            self.scale.to_bits(),
            self.exchanged,
            self.overflow,
            self.slot,
        ]
    }
}

/// The floating type `REAL` of the cells on a device, `f32` or `f64` alone: the type of their
/// flows, which it finds among the flows of either precision.
trait CellsReal: Real {
    /// The flows of `flows` where they are of this precision.
    fn flows_of(flows: &FlowsIn) -> Option<&Arc<Flows<Self>>>;
}

impl CellsReal for f32 {
    fn flows_of(flows: &FlowsIn) -> Option<&Arc<Flows<f32>>> {
        match flows {
            FlowsIn::Single(f) => Some(f),
            FlowsIn::Double(_) => None,
        }
    }
}

impl CellsReal for f64 {
    fn flows_of(flows: &FlowsIn) -> Option<&Arc<Flows<f64>>> {
        match flows {
            FlowsIn::Double(f) => Some(f),
            FlowsIn::Single(_) => None,
        }
    }
}

/// A linked field of the cells on a device as they take it: its transport's field and flows
/// ([`crate::transport::Transport::device_blood`]).
pub(crate) type DeviceField<'a> = (DeviceBlood, &'a FlowsIn);

/// The cells' flows among the flows of `fields` (one per link of `model`): those of its first
/// link of the blood phase.
///
/// # Panics
///
/// Where `fields` is not one per link of `model`.
fn cells_flows<'a>(model: &CellModel, fields: &[DeviceField<'a>]) -> &'a FlowsIn {
    assert_eq!(fields.len(), model.links.len(), "a field per link");
    let (first, _) = (model.phase_links(Phase::Blood).next())
        .expect("the model links a field of the blood phase");
    fields[first].1
}

/// The cells of the transports of the linked fields on a CUDA device ([`super::Cells::Cuda`]), in
/// the precision of their flows.
#[derive(Debug)]
pub struct DeviceCells {
    /// The cells in their precision.
    inner: Box<dyn OnDevice>,
}

/// The cells on a device in either precision.
trait OnDevice: std::fmt::Debug + Send + Sync {
    /// [`DeviceCells::takes`].
    fn takes(&self, fields: &[DeviceField<'_>]) -> bool;

    /// [`DeviceCells::step`].
    fn step(&mut self, fields: &[DeviceField<'_>], t0: f64, t1: f64) -> Result<(), VoxelError>;

    /// [`DeviceCells::amounts`].
    fn amounts(&self) -> Result<CellAmounts, VoxelError>;

    /// [`DeviceCells::each_state`].
    fn each_state(&self, states: &[usize], each: &mut EachState<'_>) -> Result<(), VoxelError>;

    /// [`DeviceCells::stored`].
    fn stored(&self) -> Result<Vec<Vec<f64>>, VoxelError>;

    /// [`DeviceCells::mapped_values`].
    fn mapped_values(&self) -> Result<Vec<Vec<f64>>, VoxelError>;

    /// [`DeviceCells::stats`].
    fn stats(&self) -> CellStats;

    /// [`DeviceCells::model`].
    fn model(&self) -> &CellModel;

    /// [`DeviceCells::device_time`].
    fn device_time(&self) -> f64;

    /// [`DeviceCells::module`].
    fn module(&self) -> &Arc<Module>;

    /// [`DeviceCells::image`].
    fn image(
        &self,
        j: usize,
        weight: ImageWeight,
        first: usize,
    ) -> Result<PendingLevels, VoxelError>;

    /// [`DeviceCells::states_address`].
    fn states_address(&self) -> (u64, u64);
}

/// What [`DeviceCells::check`] found for [`DeviceCells::new`]: the module of the cells' kernels
/// in the precision of their fields. Only `check` makes one.
pub(crate) struct Checked {
    /// The module of the cells' kernels ([`module`]).
    module: Arc<Module>,
    /// The precision of the fields checked.
    precision: Precision,
}

impl Checked {
    /// The module, for fields of `precision`.
    ///
    /// # Panics
    ///
    /// Where the fields checked were of another precision.
    fn module_of(self, precision: Precision) -> Arc<Module> {
        assert_eq!(
            self.precision, precision,
            "the cells are made of fields of the precision they were checked with"
        );
        self.module
    }
}

impl DeviceCells {
    /// The cells of the tissue cells of the transports of the linked fields `fields` (one per
    /// link of `model`, in their order) with the cell model `model`, in the precision of the
    /// flows of the first link of the blood phase, whose flows are the cells': the model's
    /// program compiled (or the module of the same program and defines found), the bile's slot
    /// of each of the cells' slots where the model links fields of the bile, each cell's stored
    /// states from [`CellModel::initial`] in its voxel, its step 0, its values of the mapped
    /// parameters at the value of `map` in its voxel (one per voxel of the grid; `None` for a
    /// model without mapped parameters) in `REAL`; the tissue's phases `shares`, the blood's the
    /// porosity of the fields of the blood phase.
    ///
    /// The cells checked by [`DeviceCells::check`] (`checked`, of the same model and of the
    /// fields of the same transports), which neither checks the device's free memory nor looks
    /// up their program again: the fields are read anew, as the scales of the fed fields may
    /// have changed them since.
    ///
    /// Errors: [`VoxelError::Contract`] for fields on flows of another precision, a field of the
    /// blood phase on other flows than the first's, fields of the bile phase on more than one
    /// flows or on flows of other tissue cells, fields on another device
    /// ([`super::other_device`]), and a model with mapped parameters without a map or a map of
    /// another number of values than the grid's voxels; [`VoxelError::Cuda`] where the driver
    /// fails.
    ///
    /// # Panics
    ///
    /// Where `fields` is not one per link of `model`, or they are of another precision than
    /// `checked`.
    pub(crate) fn new(
        model: Arc<CellModel>,
        fields: &[DeviceField<'_>],
        shares: PhaseShares,
        map: Option<&[f32]>,
        checked: Checked,
    ) -> Result<DeviceCells, VoxelError> {
        let inner: Box<dyn OnDevice> = match cells_flows(&model, fields) {
            FlowsIn::Single(f) => Box::new(GpuCells::<f32>::new(
                model,
                Arc::clone(f),
                fields,
                shares,
                map,
                checked.module_of(Precision::Single),
            )?),
            FlowsIn::Double(f) => Box::new(GpuCells::<f64>::new(
                model,
                Arc::clone(f),
                fields,
                shares,
                map,
                checked.module_of(Precision::Double),
            )?),
        };
        Ok(DeviceCells { inner })
    }

    /// Runs the refusals of the cells of `model` and `fields` (one per link, in their order)
    /// without allocating: the fields' precisions, devices and flows, the cells' need of the
    /// device's free memory and the build of their program (kept by the device). So the cells
    /// are refused before anything changes the transports; [`DeviceCells::new`] takes what it
    /// found.
    ///
    /// Errors: [`VoxelError::Contract`] for fields on flows of another precision, a field of the
    /// blood phase on other flows than the first's, fields of the bile phase on more than one
    /// flows or on flows of other tissue cells, and fields on another device
    /// ([`super::other_device`]); [`VoxelError::Memory`] where the cells do not fit the device's
    /// free memory ([`cells_bytes`]); [`VoxelError::Cells`] for a constant of the model which is
    /// not finite; [`VoxelError::Cuda`] where NVRTC or the driver fail.
    ///
    /// # Panics
    ///
    /// Where `fields` is not one per link of `model`.
    pub(crate) fn check(
        model: &CellModel,
        fields: &[DeviceField<'_>],
    ) -> Result<Checked, VoxelError> {
        let (module, precision) = match cells_flows(model, fields) {
            FlowsIn::Single(f) => (GpuCells::<f32>::check(model, f, fields)?, Precision::Single),
            FlowsIn::Double(f) => (GpuCells::<f64>::check(model, f, fields)?, Precision::Double),
        };
        Ok(Checked { module, precision })
    }

    /// Whether the fields `fields` (one per link, in their order) are those of the transports
    /// the cells were made for: each its flows and its amounts.
    pub(crate) fn takes(&self, fields: &[DeviceField<'_>]) -> bool {
        self.inner.takes(fields)
    }

    /// The split step of every cell from `t0` s to `t1` s with the fields `fields` (one per
    /// link, in their order; [`super::Cells::step`]).
    ///
    /// Errors: [`VoxelError::Contract`] for the fields of other transports than the cells' (other
    /// flows, or another field's amounts); [`VoxelError::CellStep`] naming the voxel of the least
    /// failing slot (the sweep's order, not the voxels'); [`VoxelError::Solver`] for a status the
    /// integrator does not define; [`VoxelError::Cuda`] where a launch or a copy fails.
    pub(crate) fn step(
        &mut self,
        fields: &[DeviceField<'_>],
        t0: f64,
        t1: f64,
    ) -> Result<(), VoxelError> {
        self.inner.step(fields, t0, t1)
    }

    /// The amounts in the cells ([`CellAmounts`]), summed per fixed brick on the device.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch or a copy fails.
    pub(crate) fn amounts(&self) -> Result<CellAmounts, VoxelError> {
        self.inner.amounts()
    }

    /// The concentration per voxel of each stored state of `states`, handed to `each` one after
    /// the other ([`super::Cells::each_state`]): each state copied from the device in turn.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy fails, and those of `each`.
    pub(crate) fn each_state(
        &self,
        states: &[usize],
        each: &mut EachState<'_>,
    ) -> Result<(), VoxelError> {
        self.inner.each_state(states, each)
    }

    /// The value of each stored state per voxel in double ([`super::Cells::stored`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy fails.
    pub(crate) fn stored(&self) -> Result<Vec<Vec<f64>>, VoxelError> {
        self.inner.stored()
    }

    /// The value of each mapped parameter per voxel in double ([`super::Cells::mapped_values`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy fails.
    pub(crate) fn mapped_values(&self) -> Result<Vec<Vec<f64>>, VoxelError> {
        self.inner.mapped_values()
    }

    /// The counts of the split steps so far.
    pub(crate) fn stats(&self) -> CellStats {
        self.inner.stats()
    }

    /// The cell model.
    pub(crate) fn model(&self) -> &CellModel {
        self.inner.model()
    }

    /// The time in s the device ran the kernels of the split steps and of the amounts so far,
    /// from CUDA events around each launch: the cells' own, not the transport's steps queued
    /// before them, which the stream runs first.
    pub(crate) fn device_time(&self) -> f64 {
        self.inner.device_time()
    }

    /// The module of the cells' kernels, compiled for the model's program and defines and kept
    /// by the device ([`CudaDevice::module`]): the cells of the same model on a device share it.
    pub fn module(&self) -> &Arc<Module> {
        self.inner.module()
    }

    /// The levels from `first` on of the image of the stored state `j` (a place among
    /// [`CellModel::stored`]), made on the device by the run's one pyramid of the cells' flows
    /// ([`crate::transport::pyramid::Pyramid::image`]): level 0 its concentration in its
    /// compartment per voxel as [`DeviceCells::each_state`] gives it (`kernels/cells.cu`'s
    /// `state_level`), each coarse level weighted per `weight` by the voxels' share of the
    /// tissue of the cells' phases ([`ImageWeight::share`]: the blood's, the hepatocytes' or the
    /// bile's); on their way to the host.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch, the copy or a host buffer's allocation fails.
    pub(crate) fn image(
        &self,
        j: usize,
        weight: ImageWeight,
        first: usize,
    ) -> Result<PendingLevels, VoxelError> {
        self.inner.image(j, weight, first)
    }

    /// The device address of the stored states, `y[j * slots + s]` for the stored state `j` and
    /// the slot `s` of the cells' flows, in the precision of the flows; and that of the flows'
    /// slot of each voxel, which names the flows.
    pub(crate) fn states_address(&self) -> (u64, u64) {
        self.inner.states_address()
    }
}

/// The kernels of the cells.
struct Kernels {
    /// The stored states at their start.
    start: CudaFunction,
    /// A split step.
    couple: CudaFunction,
    /// The amounts per brick.
    amounts: CudaFunction,
    /// What the cells gave each field in no law per brick.
    gave_sums: CudaFunction,
    /// Level 0 of a stored state's image.
    state_level: CudaFunction,
}

/// The time a device runs the kernels of the cells, from a pair of CUDA events recorded around
/// each launch on the engine's stream.
struct DeviceTime {
    /// The event before a launch.
    start: CudaEvent,
    /// The event after it.
    end: CudaEvent,
    /// The time of the launches so far in s.
    seconds: f64,
}

impl DeviceTime {
    /// No time yet, with the events of `device`'s context.
    ///
    /// Errors: [`VoxelError::Cuda`] where the driver fails.
    fn new(device: &CudaDevice) -> Result<DeviceTime, VoxelError> {
        let ctx = device.stream().context();
        let event = || {
            (ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)))
                .map_err(|e| cuda_error("an event of the cells' timing", e))
        };
        Ok(DeviceTime {
            start: event()?,
            end: event()?,
            seconds: 0.0,
        })
    }

    /// `launch` on `stream` between the two events; its time is added once the stream has run
    /// past it ([`DeviceTime::add`]).
    ///
    /// Errors: those of `launch`; [`VoxelError::Cuda`] where an event's record fails.
    fn around(
        &self,
        stream: &CudaStream,
        launch: impl FnOnce() -> Result<(), VoxelError>,
    ) -> Result<(), VoxelError> {
        let record = |event: &CudaEvent| {
            (event.record(stream)).map_err(|e| cuda_error("an event of the cells' timing", e))
        };
        record(&self.start)?;
        launch()?;
        record(&self.end)
    }

    /// Adds the time between the two events, once the stream has run past the second.
    ///
    /// Errors: [`VoxelError::Cuda`] where the driver fails.
    fn add(&mut self) -> Result<(), VoxelError> {
        let ms = (self.start.elapsed_ms(&self.end))
            .map_err(|e| cuda_error("the time of the cells' kernels", e))?;
        self.seconds += f64::from(ms) / 1e3;
        Ok(())
    }
}

/// A linked field of the cells on a device: its transport, as the cells were made for it.
struct LinkOnDevice<R: CellsReal> {
    /// The flows of its transport.
    flows: Arc<Flows<R>>,
    /// The address of its transport's fixed-point amounts: with its exchange's and the flows,
    /// which transport it is.
    amount: u64,
    /// The address of its transport's slots of the exchange.
    exchanged: u64,
    /// Its map of slots among the cells' ([`GpuCells::maps`]), `None` where its flows are the
    /// cells'.
    map: Option<usize>,
}

/// What the cells gave the fields in no law ([`super::CellLink::law`]) on a device.
struct Gave {
    /// Per link in no law and slot what the cell gave its field in the last split step in mM
    /// um^3, `gave[x * slots + s]` (`cells.cu`'s `gave`).
    per_slot: Buffer<f64>,
    /// Per fixed brick and link in no law the compensated sum of the last split step's.
    partials: Buffer<f64>,
    /// Per link in no law what the cells gave its field since time 0, the sum of each split
    /// step's sum ([`CellAmounts::exchanged`]).
    since: Vec<Neumaier>,
}

/// The cells of the transports of the linked fields on a CUDA device in the precision of `R`,
/// on the blood's flows.
struct GpuCells<R: CellsReal> {
    /// The device.
    device: CudaDevice,
    /// The cell model.
    model: Arc<CellModel>,
    /// The flows of the fields of the blood phase, whose words and voxels' slots the cells read:
    /// the cells' flows.
    flows: Arc<Flows<R>>,
    /// The linked fields, one per link of the model in their order.
    links: Vec<LinkOnDevice<R>>,
    /// Per other flows than the cells' (the bile's) its slot of each of the cells' slots
    /// ([`NONE`] for a node).
    maps: Vec<Buffer<u32>>,
    /// The table of the links ([`LinkArg`]), written before each split step.
    table: Buffer<u64>,
    /// The shares of the tissue's phases, the blood's the porosity of the fields of the blood.
    shares: PhaseShares,
    /// The volume of a voxel in um^3.
    volume: f64,
    /// The module of the kernels.
    module: Arc<Module>,
    /// The kernels.
    k: Kernels,
    /// The stored states, `y[j * slots + s]` for the stored state `j` and the slot `s`.
    y: Buffer<R>,
    /// The step of each slot's cell in the model's time, 0 for an estimate.
    h: Buffer<R>,
    /// The values of the mapped parameters, `mapped[m * slots + s]` for the mapped parameter `m`
    /// and the slot `s` (0 in a node's slot); `None` for a model without mapped parameters.
    mapped: Option<Buffer<R>>,
    /// The counts of a split step ([`CELL_COUNTS`]).
    counts: Buffer<u64>,
    /// The bricks' compensated sums of the amounts.
    partials: Mutex<Buffer<f64>>,
    /// What the cells gave the fields in no law, where the model links one.
    gave: Option<Gave>,
    /// The counts of the split steps so far.
    stats: CellStats,
    /// The time of the kernels of the split steps and of the amounts so far.
    time: Mutex<DeviceTime>,
    /// The device memory of the buffers given back when they are dropped: the last field.
    _released: Released,
}

impl<R: CellsReal> std::fmt::Debug for GpuCells<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuCells")
            .field("device", &self.device)
            .field("precision", &R::PRECISION)
            .field("slots", &self.flows.cells)
            .field("links", &self.links.len())
            .field("stored", &self.model.stored.len())
            .finish()
    }
}

impl<R: CellsReal> GpuCells<R> {
    /// The linked fields `fields` on the cells' flows `flows` (those of the first link of the
    /// blood phase) in the precision of `R`, and the other flows the cells map their slots to (the
    /// bile's); nothing allocated ([`DeviceCells::check`]).
    ///
    /// Errors: those of [`DeviceCells::new`] for the fields.
    #[allow(clippy::type_complexity)]
    fn links_of(
        model: &CellModel,
        flows: &Arc<Flows<R>>,
        fields: &[DeviceField<'_>],
    ) -> Result<(Vec<LinkOnDevice<R>>, Vec<Arc<Flows<R>>>), VoxelError> {
        let device = &flows.device;
        // Each link's flows: the cells' for the blood phase, one other flows for the bile.
        let mut others: Vec<Arc<Flows<R>>> = Vec::new();
        let mut links = Vec::with_capacity(fields.len());
        for (link, (field, on)) in model.links.iter().zip(fields) {
            let Some(theirs) = R::flows_of(on) else {
                return Err(super::invalid(format!(
                    "the cells link fields of one precision, {:?}, got the field '{}' in another",
                    R::PRECISION,
                    link.field
                )));
            };
            // The kernel reads every field's buffers in the context of the cells' flows.
            if theirs.device.ordinal() != device.ordinal() {
                return Err(super::other_device());
            }
            let map = match link.phase {
                Phase::Blood if Arc::ptr_eq(theirs, flows) => None,
                Phase::Blood => {
                    return Err(super::invalid(format!(
                        "the cells link the fields of the blood on one flows, got the field '{}' \
                         on other flows",
                        link.field
                    )));
                }
                Phase::Bile => match others.first() {
                    None => {
                        others.push(Arc::clone(theirs));
                        Some(0)
                    }
                    Some(bile) if Arc::ptr_eq(theirs, bile) => Some(0),
                    Some(_) => {
                        return Err(super::invalid(format!(
                            "the cells link the fields of the bile on one flows, got the field \
                             '{}' on other flows",
                            link.field
                        )));
                    }
                },
            };
            if !on_flows(field, theirs) {
                return Err(super::invalid(format!(
                    "the cells link the field of a transport on its own flows, got the field '{}' \
                     of other flows",
                    link.field
                )));
            }
            links.push(LinkOnDevice {
                flows: Arc::clone(theirs),
                amount: field.amount,
                exchanged: field.exchanged,
                map,
            });
        }
        Ok((links, others))
    }

    /// [`DeviceCells::check`] on the cells' flows `flows` in the precision of `R`: the module of
    /// the cells' kernels.
    fn check(
        model: &CellModel,
        flows: &Arc<Flows<R>>,
        fields: &[DeviceField<'_>],
    ) -> Result<Arc<Module>, VoxelError> {
        let device = &flows.device;
        GpuCells::<R>::links_of(model, flows, fields)?;
        device.ensure_fits(
            &cells_part(model),
            cells_bytes(&flows.sizes, model, R::PRECISION),
        )?;
        module(model, device, R::PRECISION)
    }

    /// [`DeviceCells::new`] on the cells' flows `flows` (those of the first link of the blood
    /// phase) in the precision of `R`, the module of their kernels `module` ([`GpuCells::check`]).
    fn new(
        model: Arc<CellModel>,
        flows: Arc<Flows<R>>,
        fields: &[DeviceField<'_>],
        shares: PhaseShares,
        map: Option<&[f32]>,
        module: Arc<Module>,
    ) -> Result<GpuCells<R>, VoxelError> {
        // The map again here, the cells' own: a mapped parameter read without one would read an
        // address of no buffer on the device.
        let map = super::check_map(&model, map, flows.voxel_slot.len())?;
        let device = flows.device.clone();
        let (links, others) = GpuCells::<R>::links_of(&model, &flows, fields)?;
        let blood = &fields[(model.phase_links(Phase::Blood).next())
            .expect("the model links a field of the blood phase")
            .0]
            .0;
        let stored = model.stored.len();
        let k = Kernels {
            start: module.function("start")?,
            couple: module.function("couple")?,
            amounts: module.function("amounts")?,
            gave_sums: module.function("gave_sums")?,
            state_level: module.function("state_level")?,
        };
        let slots = flows.cells;
        let brick_count = reduce::brick_count(flows.sizes.dims);
        let unlawed = model.links.iter().filter(|l| l.law.is_none()).count();
        // The buffers in the order of `cells_buffers`.
        let y = Buffer::zeros(&device, slots * stored)?;
        let h = Buffer::zeros(&device, slots)?;
        let counts = Buffer::zeros(&device, CELL_COUNTS)?;
        let partials = Buffer::zeros(&device, 2 * brick_count * model.amount_count())?;
        let table = Buffer::zeros(&device, LINK_WORDS * links.len())?;
        let maps = (others.iter())
            .map(|other| Buffer::from_host(&device, &slot_map(&flows, other)?))
            .collect::<Result<Vec<_>, VoxelError>>()?;
        let gave = match unlawed {
            0 => None,
            n => Some(Gave {
                per_slot: Buffer::zeros(&device, n * slots)?,
                partials: Buffer::zeros(&device, 2 * brick_count * n)?,
                since: vec![Neumaier::default(); n],
            }),
        };
        let mapped = match map {
            Some(map) => {
                let n = model.mapped_count();
                let mut values = vec![R::from_f64(0.0); n * slots];
                for (v, &s) in flows.voxel_slot.iter().enumerate() {
                    if s != NONE {
                        let at = model.mapped_at(f64::from(map[v]));
                        for (m, value) in at.enumerate() {
                            values[m * slots + s as usize] = R::from_f64(value);
                        }
                    }
                }
                Some(Buffer::from_host(&device, &values)?)
            }
            None => None,
        };
        let cells = GpuCells {
            device: device.clone(),
            model,
            flows,
            links,
            maps,
            table,
            shares,
            volume: blood.volume,
            module,
            k,
            y,
            h,
            mapped,
            counts,
            partials: Mutex::new(partials),
            gave,
            stats: CellStats::default(),
            time: Mutex::new(DeviceTime::new(&device)?),
            _released: Released(device),
        };
        let stream = cells.device.stream();
        let arg = cells.arg(0.0);
        let mut builder = stream.launch_builder(&cells.k.start);
        builder.arg(&arg);
        // SAFETY: the argument is the kernel's `Cells`; the stored states hold a value per stored
        // state and slot and the words one per slot, of the flows the cells keep alive.
        unsafe { builder.launch(linear(slots, CELL_THREADS)) }
            .map_err(|e| cuda_error("the kernel start", e))?;
        cells.device.synchronize()?;
        Ok(cells)
    }

    /// The kernels' arguments for the split step `span` in the model's time (0 for a kernel
    /// which takes none): the table of the links, which a split step writes before its launch.
    fn arg(&self, span: f64) -> CellsArg {
        let stream = self.device.stream();
        CellsArg {
            slots: self.flows.cells as u64,
            blood: self.shares.blood,
            bile: self.shares.bile,
            volume: self.volume,
            span,
            atol: self.model.integration_atol(self.shares),
            links: address(&self.table, stream),
            gave: (self.gave.as_ref()).map_or(0, |g| address(&g.per_slot, stream)),
            word: address(&self.flows.word, stream),
            y: address(&self.y, stream),
            h: address(&self.h, stream),
            counts: address(&self.counts, stream),
            mapped: (self.mapped.as_ref()).map_or(0, |m| address(m, stream)),
        }
    }

    /// Launches `function` of the shape of `amounts` (`cell_brick_sums`: the cells' argument, the
    /// voxels' slots, the grid's dims and the partials `out`), timed, and returns the compensated
    /// sum of each of its `count` quantities over the bricks, combined in the CPU's order
    /// ([`tree_combine`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where the launch or the copy fails.
    fn brick_sums(
        &self,
        function: &CudaFunction,
        what: &str,
        out: &Buffer<f64>,
        count: usize,
    ) -> Result<Vec<Neumaier>, VoxelError> {
        let dims = self.flows.sizes.dims;
        let brick_count = reduce::brick_count(dims);
        let stream = self.device.stream();
        let arg = self.arg(0.0);
        let slot = address(&self.flows.voxel_slots, stream);
        let [nx, ny, nz] = dims.map(|n| n as u64);
        let partials = address(out, stream);
        let mut time = (self.time.lock()).unwrap_or_else(|e| e.into_inner());
        time.around(stream, || {
            let mut builder = stream.launch_builder(function);
            builder
                .arg(&arg)
                .arg(&slot)
                .arg(&nx)
                .arg(&ny)
                .arg(&nz)
                .arg(&partials);
            // SAFETY: the arguments are the kernel's, in number, type and order; the voxels'
            // slots hold one per voxel of the grid of `dims`, the stored states one per stored
            // state and slot, what the cells gave one per link in no law and slot, and the
            // partials two per brick and quantity.
            unsafe { builder.launch(linear(LANES * brick_count, AMOUNT_THREADS)) }
                .map(|_| ())
                .map_err(|e| cuda_error(&format!("the kernel {what}"), e))
        })?;
        let parts = download(
            &self.device,
            out,
            0..2 * brick_count * count,
            &format!("the cells' {what} from the device"),
        )?;
        time.add()?;
        drop(time);
        let pairs = parts.as_chunks::<2>().0;
        Ok((0..count)
            .map(|q| {
                let bricks: Vec<Neumaier> = (0..brick_count)
                    .map(|b| {
                        let [sum, c] = pairs[b * count + q];
                        Neumaier::from_parts(sum, c)
                    })
                    .collect();
                tree_combine(&bricks)
            })
            .collect())
    }

    /// Per stored state of `states`, `value(j, y, t)` of each voxel's cell (its stored state
    /// `y` and its tissue fraction `t`), NaN where the voxel holds none, handed to `each` one
    /// state after the other: the words of the slots copied from the device once, each state's
    /// values copied and made on the host one at a time.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy fails, and those of `each`.
    fn per_voxel<T: Send + Sync + Copy>(
        &self,
        states: &[usize],
        nan: T,
        value: impl Fn(usize, R, f64) -> T + Sync,
        each: &mut dyn FnMut(usize, Vec<T>) -> Result<(), VoxelError>,
    ) -> Result<(), VoxelError> {
        let slots = self.flows.cells;
        let what = "the cells' states from the device";
        let word = download(&self.device, &self.flows.word, 0..slots, what)?;
        for &j in states {
            let y = download(&self.device, &self.y, j * slots..(j + 1) * slots, what)?;
            let values = (self.flows.voxel_slot.par_iter())
                .map(|&s| match s {
                    NONE => nan,
                    s => {
                        let t = f64::from(slot_tissue(word[s as usize]));
                        value(j, y[s as usize], t)
                    }
                })
                .collect();
            drop(y);
            each(j, values)?;
        }
        Ok(())
    }
}

impl<R: CellsReal> OnDevice for GpuCells<R> {
    fn takes(&self, fields: &[DeviceField<'_>]) -> bool {
        fields.len() == self.links.len()
            && (fields.iter().zip(&self.links)).all(|((field, on), link)| {
                R::flows_of(on).is_some_and(|f| Arc::ptr_eq(f, &link.flows))
                    && field.amount == link.amount
                    && field.exchanged == link.exchanged
                    && on_flows(field, &link.flows)
            })
    }

    fn step(&mut self, fields: &[DeviceField<'_>], t0: f64, t1: f64) -> Result<(), VoxelError> {
        if !self.takes(fields) {
            return Err(other_blood());
        }
        let stream = self.device.stream().clone();
        let start = [u64::MAX, 0, 0, 0];
        (stream.memcpy_htod(&start, &mut self.counts.slice))
            .map_err(|e| cuda_error("the cells' counts to the device", e))?;
        let table: Vec<u64> = (fields.iter().zip(&self.links))
            .flat_map(|((field, _), link)| {
                let arg = LinkArg {
                    u: field.u,
                    amount: field.amount,
                    scale: field.scale,
                    exchanged: field.exchanged,
                    overflow: field.overflow,
                    slot: link.map.map_or(0, |m| address(&self.maps[m], &stream)),
                };
                arg.words()
            })
            .collect();
        (stream.memcpy_htod(&table, &mut self.table.slice))
            .map_err(|e| cuda_error("the table of the cells' links to the device", e))?;
        let span = (t1 - t0) / self.model.time_unit_s;
        let arg = self.arg(span);
        let mut time = (self.time.lock()).unwrap_or_else(|e| e.into_inner());
        time.around(&stream, || {
            let mut builder = stream.launch_builder(&self.k.couple);
            builder.arg(&arg);
            // SAFETY: the argument is the kernel's `Cells`: the table holds the fields of the
            // transports of the links, written above in the stream's order (their values,
            // amounts, slots of the exchange and overflow words, of the flows the cells keep
            // alive; the amounts and slots in single precision, which alone reads them), and the
            // bile's map of slots one per slot; what the cells gave one per link in no law and
            // slot; the words, stored states, steps and counts the cells' own, of their sizes.
            unsafe { builder.launch(linear(self.flows.cells, CELL_THREADS)) }
                .map(|_| ())
                .map_err(|e| cuda_error("the kernel couple", e))
        })?;
        let counts = download(
            &self.device,
            &self.counts,
            0..CELL_COUNTS,
            "the cells' counts",
        )?;
        time.add()?;
        drop(time);
        if counts[0] != u64::MAX {
            let (slot, status) = ((counts[0] >> 32) as u32, counts[0] as u32 as i32);
            let v = (self.flows.voxel_slot.par_iter())
                .position_first(|&s| s == slot)
                .expect("a failing slot is a tissue cell's");
            let voxel = crate::grid::ijk(self.flows.sizes.dims, v);
            return Err(failure(&self.model, voxel, t0, t1, status));
        }
        // What the cells gave each field in no law, per fixed brick of the grid.
        if let Some(gave) = &self.gave {
            let n = gave.since.len();
            let sums = self.brick_sums(&self.k.gave_sums, "gave_sums", &gave.partials, n)?;
            let gave = self.gave.as_mut().expect("what the cells gave");
            for (since, sum) in gave.since.iter_mut().zip(sums) {
                since.merge(sum);
            }
        }
        let stats = &mut self.stats;
        stats.split_steps += 1;
        stats.accepted += counts[1];
        stats.rejected += counts[2];
        stats.projection = stats.projection.max(f64::from_bits(counts[3]));
        Ok(())
    }

    fn amounts(&self) -> Result<CellAmounts, VoxelError> {
        let partials = (self.partials.lock()).unwrap_or_else(|e| e.into_inner());
        let count = self.model.amount_count();
        let sums = self.brick_sums(&self.k.amounts, "amounts", &partials, count)?;
        drop(partials);
        let mut amounts: Vec<f64> = (sums.into_iter())
            .map(|sum| self.volume * sum.value())
            .collect();
        let species = (self.model.stored.iter())
            .filter(|&&k| self.model.species[k])
            .count();
        let coupled = amounts.split_off(species);
        Ok(CellAmounts {
            states: amounts,
            coupled,
            exchanged: (self.gave.as_ref())
                .map_or(Vec::new(), |g| g.since.iter().map(|s| s.value()).collect()),
        })
    }

    fn each_state(&self, states: &[usize], each: &mut EachState<'_>) -> Result<(), VoxelError> {
        let (model, shares, volume) = (&self.model, self.shares, self.volume);
        let value = |j: usize, y: R, t| {
            as_value(y.to_f64() / size(model, shares, model.stored[j], t, volume))
        };
        self.per_voxel(states, f32::NAN, value, each)
    }

    fn stored(&self) -> Result<Vec<Vec<f64>>, VoxelError> {
        let all: Vec<usize> = (0..self.model.stored.len()).collect();
        let mut stored = Vec::with_capacity(all.len());
        self.per_voxel(&all, f64::NAN, |_, y, _| y.to_f64(), &mut |_, values| {
            stored.push(values);
            Ok(())
        })?;
        Ok(stored)
    }

    fn mapped_values(&self) -> Result<Vec<Vec<f64>>, VoxelError> {
        let Some(mapped) = &self.mapped else {
            return Ok(Vec::new());
        };
        let slots = self.flows.cells;
        let what = "the cells' mapped parameters from the device";
        let count = self.model.mapped_count();
        let values = download(&self.device, mapped, 0..count * slots, what)?;
        Ok((0..count)
            .map(|m| {
                (self.flows.voxel_slot.iter())
                    .map(|&s| match s {
                        NONE => f64::NAN,
                        s => values[m * slots + s as usize].to_f64(),
                    })
                    .collect()
            })
            .collect())
    }

    fn stats(&self) -> CellStats {
        self.stats
    }

    fn model(&self) -> &CellModel {
        &self.model
    }

    fn device_time(&self) -> f64 {
        (self.time.lock())
            .unwrap_or_else(|e| e.into_inner())
            .seconds
    }

    fn module(&self) -> &Arc<Module> {
        &self.module
    }

    fn image(
        &self,
        j: usize,
        weight: ImageWeight,
        first: usize,
    ) -> Result<PendingLevels, VoxelError> {
        assert!(j < self.model.stored.len(), "a stored state");
        let stream = self.device.stream();
        let arg = self.arg(0.0);
        let slot = address(&self.flows.voxel_slots, stream);
        let j = j as u64;
        (self.flows.pyramid).image(weight, self.shares, first, |out, chunk| {
            let mut builder = stream.launch_builder(&self.k.state_level);
            builder.arg(&arg).arg(&slot).arg(chunk).arg(&j).arg(&out);
            // SAFETY: the arguments are the kernel's, in number, type and order; the voxels'
            // slots hold one per voxel of the grid, the stored states one per stored state (`j`
            // among them) and slot, the words one per slot, `chunk` is of the grid's level 0 and
            // `out` holds a `float` of each of its voxels.
            unsafe { builder.launch(linear(chunk.values(), AMOUNT_THREADS)) }
                .map(|_| ())
                .map_err(|e| cuda_error("the kernel state_level", e))
        })
    }

    fn states_address(&self) -> (u64, u64) {
        let stream = self.device.stream();
        (
            address(&self.y, stream),
            address(&self.flows.voxel_slots, stream),
        )
    }
}

/// The bytes of local memory per thread of each kernel of the cells of `model` on `device` in
/// `precision`, by its name: the driver reserves them for every thread the device holds at once.
/// The program is built as the cells build it ([`CudaDevice::module`]).
///
/// Errors: [`VoxelError::Cells`] for a constant of the model which is not finite;
/// [`VoxelError::Cuda`] where NVRTC or the driver fail.
pub fn kernels_local_bytes(
    model: &CellModel,
    device: &CudaDevice,
    precision: contracts::Precision,
) -> Result<Vec<(String, i32)>, VoxelError> {
    let module = module(model, device, precision)?;
    ["start", "couple", "amounts", "gave_sums", "state_level"]
        .iter()
        .map(|&name| {
            let bytes = module.function(name)?.local_size_bytes();
            let what = format!("the local memory of the kernel {name}");
            bytes
                .map(|b| (name.to_string(), b))
                .map_err(|e| cuda_error(&what, e))
        })
        .collect()
}

/// The module of the kernels of the cells of `model` on `device` in `precision`: the model's
/// program compiled ([`CudaDevice::module`]), or the module of the same program and defines found.
///
/// Errors: [`VoxelError::Cells`] for a constant of the model which is not finite;
/// [`VoxelError::Cuda`] where NVRTC or the driver fail.
pub(crate) fn module(
    model: &CellModel,
    device: &CudaDevice,
    precision: contracts::Precision,
) -> Result<Arc<Module>, VoxelError> {
    let (name, program, defines) = program(model)?;
    let flags: Vec<&str> = defines.iter().map(String::as_str).collect();
    device.module(&name, &program, precision, &flags)
}

/// Whether `blood` is of a transport on `flows` in their precision: their words, voxels' slots
/// and slots.
fn on_flows<R: CellsReal>(blood: &DeviceBlood, flows: &Flows<R>) -> bool {
    let stream = flows.device.stream();
    blood.word == address(&flows.word, stream)
        && blood.voxel_slot == address(&flows.voxel_slots, stream)
        && blood.slots == flows.cells as u64
        && blood.single == (R::PRECISION == contracts::Precision::Single)
}

/// The slot of `other` of each slot of the cells' flows `cells` from the voxels' slots of both
/// ([`NONE`] for a node of the cells' graph): every tissue cell of the cells' flows is one of
/// `other`'s, and `other` has no other.
///
/// Errors: [`VoxelError::Contract`] where the two flows have other tissue cells.
fn slot_map<R: CellsReal>(cells: &Flows<R>, other: &Flows<R>) -> Result<Vec<u32>, VoxelError> {
    let differ = || {
        super::invalid(
            "the cells link the fields of one tissue: the linked fields' flows have other tissue \
             cells"
                .into(),
        )
    };
    if cells.voxel_slot.len() != other.voxel_slot.len() {
        return Err(differ());
    }
    let mut map = vec![NONE; cells.cells];
    for (&ours, &theirs) in cells.voxel_slot.iter().zip(&other.voxel_slot) {
        match (ours, theirs) {
            (NONE, NONE) => {}
            (NONE, _) | (_, NONE) => return Err(differ()),
            (ours, theirs) => map[ours as usize] = theirs,
        }
    }
    Ok(map)
}

/// The error of a step with the fields of other transports than the cells'.
fn other_blood() -> VoxelError {
    super::other_transport()
}

/// A compile-time array `name` of the type `ty` holding `values` (one 0 where there are none),
/// which the coupling reads at compile-time indices alone (`cells.cu`'s `cell_for`), so the values
/// it keeps per state and per link stay in registers.
fn constexpr_array(ty: &str, name: &str, values: &[String]) -> String {
    let values = if values.is_empty() {
        "0".to_string()
    } else {
        values.join(", ")
    };
    format!("constexpr {ty} {name}[] = {{{values}}};\n")
}

/// The program of the cells of `model`, its name and its defines (see the module documentation).
///
/// Errors: [`VoxelError::Cells`] for a constant of the model which is not finite.
fn program(model: &CellModel) -> Result<(String, String, Vec<String>), VoxelError> {
    let ints = |values: &mut dyn Iterator<Item = i64>| -> Vec<String> {
        values.map(|v| v.to_string()).collect()
    };
    let doubles = |values: &mut dyn Iterator<Item = f64>, what: &str| {
        values
            .map(|v| literal(v, &format!("{what} of the cell model")))
            .collect::<Result<Vec<String>, String>>()
            .map_err(VoxelError::Cells)
    };
    let index = |i: Option<usize>| i.map_or(-1, |i| i as i64);
    let mut law_start = vec![0usize];
    for law in &model.laws {
        law_start.push(law_start.last().unwrap() + law.states.len());
    }
    let terms: Vec<(usize, f64)> = (model.laws.iter())
        .flat_map(|l| l.states.iter().copied())
        .collect();
    // Per closing link, in the order of the links, the terms of its field's amount in the cells.
    let closing: Vec<usize> = (0..model.links.len())
        .filter(|&l| model.closes(l))
        .collect();
    let mut coupled_start = vec![0usize];
    let mut coupled = Vec::new();
    for &l in &closing {
        coupled.extend(super::coupled_terms(model, l));
        coupled_start.push(coupled.len());
    }
    // Per link its place among the links in no law.
    let mut unlawed = 0;
    let unlawed_of: Vec<i64> = (model.links.iter())
        .map(|link| match link.law {
            Some(_) => -1,
            None => {
                unlawed += 1;
                unlawed - 1
            }
        })
        .collect();
    let mut linked = vec![0i64; model.source.state_ids.len()];
    for link in &model.links {
        linked[link.state] = 1;
    }
    let compartment = |k: usize| match model.compartment[k] {
        CellCompartment::None => (0, 0.0),
        CellCompartment::Blood => (1, 0.0),
        CellCompartment::Cells => (2, 0.0),
        CellCompartment::Fixed(litres) => (3, litres),
        CellCompartment::Bile => (4, 0.0),
    };
    let start = |k: usize| match model.initial[k] {
        CellInitial::Concentration(c) => (1, c),
        CellInitial::Value(v) => (0, v),
    };
    let stored = &model.stored;
    let species_amounts = (stored.iter()).filter(|&&k| model.species[k]).count();
    let mut constants = String::from(
        "\n// The cell model's constants (crates/voxel/src/cells/gpu.rs writes them).\n",
    );
    for (name, value) in [
        ("CELL_STORED_N", stored.len()),
        ("CELL_P", model.source.parameter_ids.len()),
        ("CELL_BILE", usize::from(model.bile)),
        ("CELL_FIXED_N", model.fixed.len()),
        ("CELL_LINKS", model.links.len()),
        ("CELL_UNLAWED", unlawed as usize),
        ("CELL_LAWS", model.laws.len()),
        ("CELL_AMOUNTS", model.amount_count()),
        ("CELL_SPECIES_AMOUNTS", species_amounts),
    ] {
        constants += &format!("constexpr int {name} = {value};\n");
    }
    constants += &format!(
        "constexpr double CELL_RTOL = {};\nconstexpr double CELL_LITRES_PER_UM3 = {};\n",
        literal(model.rtol, "the relative tolerance of the cell model")
            .map_err(VoxelError::Cells)?,
        literal(LITRES_PER_UM3, "litres per um^3").map_err(VoxelError::Cells)?
    );
    let links = &model.links;
    constants += &constexpr_array(
        "int",
        "CELL_LINK_STATE",
        &ints(&mut links.iter().map(|l| l.state as i64)),
    );
    let phase = |p: Phase| match p {
        Phase::Blood => 0,
        Phase::Bile => 1,
    };
    constants += &constexpr_array(
        "int",
        "CELL_LINK_PHASE",
        &ints(&mut links.iter().map(|l| phase(l.phase))),
    );
    constants += &constexpr_array(
        "int",
        "CELL_LINK_CLOSES",
        &ints(&mut (0..links.len()).map(|l| i64::from(model.closes(l)))),
    );
    constants += &constexpr_array(
        "int",
        "CELL_LINK_UNLAWED",
        &ints(&mut unlawed_of.into_iter()),
    );
    constants += &constexpr_array("int", "CELL_LINKED", &ints(&mut linked.into_iter()));
    constants += &constexpr_array(
        "int",
        "CELL_LAW_CLOSING",
        &ints(&mut model.laws.iter().map(|l| index(l.closing))),
    );
    constants += &constexpr_array(
        "int",
        "CELL_STORED",
        &ints(&mut stored.iter().map(|&k| k as i64)),
    );
    constants += &constexpr_array(
        "int",
        "CELL_SPECIES",
        &ints(&mut model.species.iter().map(|&s| i64::from(s))),
    );
    constants += &constexpr_array(
        "int",
        "CELL_LAW_START",
        &ints(&mut law_start.into_iter().map(|i| i as i64)),
    );
    constants += &constexpr_array(
        "int",
        "CELL_LAW_STATE",
        &ints(&mut terms.iter().map(|&(k, _)| k as i64)),
    );
    let w = doubles(&mut terms.iter().map(|&(_, w)| w), "a coefficient of a law")?;
    constants += &constexpr_array("double", "CELL_LAW_W", &w);
    let constant = |p: &CellParameterValue| match p {
        CellParameterValue::Constant(value) => *value,
        CellParameterValue::Mapped { .. } => 0.0,
    };
    let parameters = doubles(&mut model.parameters.iter().map(constant), "a parameter")?;
    constants += &array("double", "CELL_PARAMETER", &parameters);
    let mut next = 0;
    let mapped_of = (model.parameters.iter()).map(|p| match p.is_mapped() {
        true => {
            next += 1;
            next - 1
        }
        false => -1,
    });
    constants += &array(
        "int",
        "CELL_PARAMETER_MAPPED",
        &ints(&mut mapped_of.into_iter()),
    );
    let litres = doubles(
        &mut model.fixed.iter().copied(),
        "a fixed compartment's size",
    )?;
    constants += &array("double", "CELL_FIXED_LITRES", &litres);
    constants += &array(
        "int",
        "CELL_COMPARTMENT",
        &ints(&mut stored.iter().map(|&k| compartment(k).0)),
    );
    let fixed = doubles(&mut stored.iter().map(|&k| compartment(k).1), "a size")?;
    constants += &array("double", "CELL_FIXED", &fixed);
    constants += &array(
        "int",
        "CELL_START_CONCENTRATION",
        &ints(&mut stored.iter().map(|&k| start(k).0)),
    );
    let starts = doubles(&mut stored.iter().map(|&k| start(k).1), "a start")?;
    constants += &array("double", "CELL_START", &starts);
    let amount_stored = (stored.iter().enumerate())
        .filter(|&(_, &k)| model.species[k])
        .map(|(j, _)| j as i64);
    constants += &array(
        "int",
        "CELL_AMOUNT_STORED",
        &ints(&mut amount_stored.into_iter()),
    );
    constants += &array(
        "int",
        "CELL_COUPLED_START",
        &ints(&mut coupled_start.into_iter().map(|i| i as i64)),
    );
    constants += &array(
        "int",
        "CELL_COUPLED_STORED",
        &ints(&mut coupled.iter().map(|&(j, _)| j as i64)),
    );
    let coupled_w = doubles(
        &mut coupled.iter().map(|&(_, w)| w),
        "a coefficient of a closing link's law",
    )?;
    constants += &array("double", "CELL_COUPLED_W", &coupled_w);
    let program = format!("{}\n{constants}\n{REDUCE}\n{SOURCE}", model.source.code);
    let defines = vec![
        format!("-DCELL_POINT={}", model.source.point_function),
        format!("-DCELL_N={}", model.source.state_ids.len()),
        format!("-DCELL_MAX_STEPS={}", model.max_steps),
        // The coupling's loops over the model's tables are lambdas (`cells.cu`'s `cell_for`),
        // which NVRTC compiles for the device where unannotated functions are the device's.
        "-default-device".to_string(),
    ];
    let mut hash = Sha256::new();
    hash.update(program.as_bytes());
    for define in &defines {
        hash.update(b"\n");
        hash.update(define.as_bytes());
    }
    let digest: String = (hash.finalize().iter().take(8))
        .map(|b| format!("{b:02x}"))
        .collect();
    Ok((format!("cells-{digest}"), program, defines))
}

#[cfg(test)]
mod tests {
    use crate::cuda::literal;

    #[test]
    fn a_literal_reads_back_as_its_double() {
        for x in [
            0.0,
            -0.0,
            1.0,
            0.15,
            -2.5e-300,
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE / 3.0,
            f64::MAX,
            1e-6,
        ] {
            let text = literal(x, "x").unwrap();
            let (sign, rest) = match text.strip_prefix('-') {
                Some(rest) => (-1.0, rest),
                None => (1.0, text.as_str()),
            };
            let value = match rest.strip_prefix("0x") {
                None => 0.0,
                Some(hex) => {
                    let (mantissa, exponent) = hex.split_once('p').unwrap();
                    let (whole, fraction) = mantissa.split_once('.').unwrap();
                    let bits = u64::from_str_radix(fraction, 16).unwrap();
                    let whole: f64 = whole.parse().unwrap();
                    let exponent: i32 = exponent.parse().unwrap();
                    (whole + bits as f64 / 2f64.powi(52)) * 2f64.powi(exponent)
                }
            };
            assert_eq!((sign * value).to_bits(), x.to_bits(), "{x:e}: {text}");
        }
        assert!(literal(f64::NAN, "x").is_err());
        assert!(literal(f64::INFINITY, "x").is_err());
    }
}
