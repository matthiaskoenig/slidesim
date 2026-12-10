//! The cells on a CUDA device ([`super::Cells::Cuda`]): the cell of each tissue cell of a
//! transport on its flows, one thread per slot, each step [`super::coupling::couple`] operation
//! for operation in the precision of the flows (`kernels/cells.cu`).
//!
//! The program of a cell model is its CUDA source ([`CellModel::source`], whose per-point entry
//! the kernel calls in the same translation unit), the model's constants written after it as
//! constant arrays and numbers (the laws, the stored states, their starts and compartments, the
//! parameters, the relative tolerance; each double as the hexadecimal literal of its bits), then
//! `kernels/reduce.cuh` and `kernels/cells.cu`. It is compiled through [`CudaDevice::module`]
//! under the name `cells-<the first 16 hexadecimal digits of the SHA-256 of the program and its
//! defines>` with `-DCELL_POINT=<the per-point entry>`, `-DCELL_N=<states>`,
//! `-DCELL_LINK=<the coupled state>` and `-DCELL_MAX_STEPS=<CellModel::max_steps>`: one module
//! per model, its relative tolerance and its budget of step attempts, the same model once per
//! device. What depends on the run, the shares of the tissue's phases, the voxel's volume and the
//! integrator's absolute tolerance ([`CellModel::integration_atol`]), the kernels take as
//! arguments.
//!
//! The cells keep per slot (the nodes' unused) their stored states and their step in `REAL`; a
//! split step reads and writes the transport's blood ([`DeviceBlood`]) in place, after the steps
//! queued on the engine's stream, and reads its counts back: the failure (the least slot that
//! failed and its status), the step attempts and the largest projection, integers all; CUDA
//! events around the launches of the split steps and of the amounts time the cells' kernels
//! alone ([`DeviceCells::device_time`]). The
//! amounts are summed per fixed brick of the grid on the device and the bricks' sums combined on
//! the host by [`tree_combine`], the CPU's shape ([`crate::reduce`]): in double the CPU's sums of
//! the same values.

use std::sync::{Arc, Mutex};

use cudarc::driver::{CudaEvent, CudaFunction, CudaStream, DeviceRepr, PushKernelArg, sys};
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use contracts::Phase;

use super::{
    CellAmounts, CellCompartment, CellInitial, CellModel, CellStats, EachState, LITRES_PER_UM3,
    PhaseShares, failure, size,
};
use crate::VoxelError;
use crate::cuda::memory::{Buffer, CELL_COUNTS, Released, cells_bytes, cells_part};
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
    u: u64,
    amount: u64,
    scale: f64,
    exchanged: u64,
    word: u64,
    y: u64,
    h: u64,
    counts: u64,
    bile_u: u64,
    bile_amount: u64,
    bile_scale: f64,
    bile_exchanged: u64,
    bile_slot: u64,
    overflow: u64,
    bile_overflow: u64,
}

// The kernels' `Cells` holds 21 fields of 8 bytes.
const _: () = assert!(std::mem::size_of::<CellsArg>() == 21 * 8);

// SAFETY: plain old data of the kernels' `Cells`, field for field.
unsafe impl DeviceRepr for CellsArg {}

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

/// The cells of a transport on a CUDA device ([`super::Cells::Cuda`]), in the precision of its
/// flows.
#[derive(Debug)]
pub struct DeviceCells {
    /// The cells in their precision.
    inner: Box<dyn OnDevice>,
}

/// The cells on a device in either precision.
trait OnDevice: std::fmt::Debug + Send + Sync {
    /// [`DeviceCells::takes`].
    fn takes(&self, blood: &DeviceBlood, flows: &FlowsIn) -> bool;

    /// [`DeviceCells::takes_bile`].
    fn takes_bile(&self, bile: Option<(&DeviceBlood, &FlowsIn)>) -> bool;

    /// [`DeviceCells::step`].
    fn step(
        &mut self,
        blood: &DeviceBlood,
        flows: &FlowsIn,
        bile: Option<(DeviceBlood, &FlowsIn)>,
        t0: f64,
        t1: f64,
    ) -> Result<(), VoxelError>;

    /// [`DeviceCells::amounts`].
    fn amounts(&self) -> Result<CellAmounts, VoxelError>;

    /// [`DeviceCells::each_state`].
    fn each_state(&self, states: &[usize], each: &mut EachState<'_>) -> Result<(), VoxelError>;

    /// [`DeviceCells::stored`].
    fn stored(&self) -> Result<Vec<Vec<f64>>, VoxelError>;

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

impl DeviceCells {
    /// The cells of the tissue cells of the transport whose blood is `blood` on `flows`, with the
    /// cell model `model`, in the precision of the flows, linked to the bile `bile` of the
    /// transport of the bile's field on its flows where the model has a bile link: the model's
    /// program compiled (or the module of the same program and defines found), the bile's slot
    /// of each blood's slot, each cell's stored states from [`CellModel::initial`] in its voxel,
    /// its step 0; the tissue's phases `shares`, the blood's the porosity of the blood's field.
    ///
    /// Errors: [`VoxelError::Contract`] for a bile on flows of another precision or of other
    /// tissue cells; [`VoxelError::Memory`] where the cells do not fit the device's free memory
    /// ([`cells_bytes`]), checked before anything is allocated; [`VoxelError::Cells`] for a
    /// constant of the model which is not finite; [`VoxelError::Cuda`] where NVRTC or the driver
    /// fail.
    pub(crate) fn new(
        model: Arc<CellModel>,
        blood: &DeviceBlood,
        flows: &FlowsIn,
        bile: Option<(DeviceBlood, &FlowsIn)>,
        shares: PhaseShares,
    ) -> Result<DeviceCells, VoxelError> {
        let inner: Box<dyn OnDevice> = match flows {
            FlowsIn::Single(f) => Box::new(GpuCells::<f32>::new(
                model,
                blood,
                Arc::clone(f),
                bile,
                shares,
            )?),
            FlowsIn::Double(f) => Box::new(GpuCells::<f64>::new(
                model,
                blood,
                Arc::clone(f),
                bile,
                shares,
            )?),
        };
        Ok(DeviceCells { inner })
    }

    /// Whether the blood `blood` on `flows` is that of the transport the cells were made for: its
    /// flows and its amounts.
    pub(crate) fn takes(&self, blood: &DeviceBlood, flows: &FlowsIn) -> bool {
        self.inner.takes(blood, flows)
    }

    /// Whether the bile `bile` on its flows is that of the bile's transport the cells were made
    /// for, none where they have no bile link: its flows and its amounts.
    pub(crate) fn takes_bile(&self, bile: Option<(&DeviceBlood, &FlowsIn)>) -> bool {
        self.inner.takes_bile(bile)
    }

    /// The split step of every cell from `t0` s to `t1` s with the blood `blood` on `flows` and,
    /// with a bile link, the bile `bile` on its flows ([`super::Cells::step`]).
    ///
    /// Errors: [`VoxelError::Contract`] for the blood of another transport than the cells' (other
    /// flows, or another field's fixed-point amounts), the bile of another than theirs (or a bile
    /// without a bile link, none with one); [`VoxelError::CellStep`] naming the voxel of the least
    /// failing slot (the sweep's order, not the voxels'); [`VoxelError::Solver`] for a status the
    /// integrator does not define; [`VoxelError::Cuda`] where a launch or a copy fails.
    pub(crate) fn step(
        &mut self,
        blood: &DeviceBlood,
        flows: &FlowsIn,
        bile: Option<(DeviceBlood, &FlowsIn)>,
        t0: f64,
        t1: f64,
    ) -> Result<(), VoxelError> {
        self.inner.step(blood, flows, bile, t0, t1)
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

/// The bile's field of the cells on a device, linked to its transport.
struct BileOnDevice<R: CellsReal> {
    /// The flows of the bile's transport, whose voxels' slots the slots' map was made from.
    flows: Arc<Flows<R>>,
    /// The fixed-point amounts of the bile's transport (single precision): with the flows, which
    /// transport it is.
    amount: u64,
    /// The bile's slot of each slot of the blood's flows ([`NONE`] for a node).
    slot: Buffer<u32>,
}

/// The cells of a transport on a CUDA device in the precision of `R`, on its flows.
struct GpuCells<R: CellsReal> {
    /// The device.
    device: CudaDevice,
    /// The cell model.
    model: Arc<CellModel>,
    /// The flows of the transport the cells exchange with, whose words and voxels' slots they
    /// read.
    flows: Arc<Flows<R>>,
    /// The fixed-point amounts of the transport's blood (single precision): with the flows, which
    /// transport it is.
    amount: u64,
    /// The bile's field, where the cells have a bile link.
    bile: Option<BileOnDevice<R>>,
    /// The shares of the tissue's phases, the blood's the field's porosity.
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
    /// The counts of a split step ([`CELL_COUNTS`]).
    counts: Buffer<u64>,
    /// The bricks' compensated sums of the amounts.
    partials: Mutex<Buffer<f64>>,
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
            .field("stored", &self.model.stored.len())
            .finish()
    }
}

impl<R: CellsReal> GpuCells<R> {
    /// [`DeviceCells::new`] on `flows` in the precision of `R`.
    fn new(
        model: Arc<CellModel>,
        blood: &DeviceBlood,
        flows: Arc<Flows<R>>,
        bile: Option<(DeviceBlood, &FlowsIn)>,
        shares: PhaseShares,
    ) -> Result<GpuCells<R>, VoxelError> {
        let device = flows.device.clone();
        if !on_flows(blood, &flows) {
            return Err(other_blood());
        }
        let bile_flows = match &bile {
            None => None,
            Some((bile_blood, bile_flows)) => match R::flows_of(bile_flows) {
                // The kernel reads the bile's buffers in the blood's context.
                Some(f) if f.device.ordinal() != device.ordinal() => {
                    return Err(super::other_device());
                }
                Some(f) if on_flows(bile_blood, f) => Some((Arc::clone(f), bile_blood.amount)),
                Some(_) => {
                    return Err(super::invalid(
                        "the cells link the bile of a transport on its own flows, got the bile \
                         of other flows"
                            .into(),
                    ));
                }
                None => {
                    return Err(super::invalid(format!(
                        "the cells link the bile of a transport in the precision of the blood's, \
                         {:?}, got the bile in another",
                        R::PRECISION
                    )));
                }
            },
        };
        let stored = model.stored.len();
        device.ensure_fits(
            &cells_part(&model),
            cells_bytes(&flows.sizes, &model, R::PRECISION),
        )?;
        let module = module(&model, &device, R::PRECISION)?;
        let k = Kernels {
            start: module.function("start")?,
            couple: module.function("couple")?,
            amounts: module.function("amounts")?,
            state_level: module.function("state_level")?,
        };
        let slots = flows.cells;
        let brick_count = reduce::brick_count(flows.sizes.dims);
        // The buffers in the order of `cells_buffers`, the bile's slots last.
        let y = Buffer::zeros(&device, slots * stored)?;
        let h = Buffer::zeros(&device, slots)?;
        let counts = Buffer::zeros(&device, CELL_COUNTS)?;
        let partials = Buffer::zeros(&device, 2 * brick_count * model.amount_count())?;
        let bile = match bile_flows {
            None => None,
            Some((bile_flows, amount)) => {
                let map = bile_slots(&flows, &bile_flows)?;
                Some(BileOnDevice {
                    slot: Buffer::from_host(&device, &map)?,
                    flows: bile_flows,
                    amount,
                })
            }
        };
        let cells = GpuCells {
            device: device.clone(),
            model,
            flows,
            amount: blood.amount,
            bile,
            shares,
            volume: blood.volume,
            module,
            k,
            y,
            h,
            counts,
            partials: Mutex::new(partials),
            stats: CellStats::default(),
            time: Mutex::new(DeviceTime::new(&device)?),
            _released: Released(device),
        };
        let stream = cells.device.stream();
        let arg = cells.arg(None, None, 0.0);
        let mut builder = stream.launch_builder(&cells.k.start);
        builder.arg(&arg);
        // SAFETY: the argument is the kernel's `Cells`; the stored states hold a value per stored
        // state and slot and the words one per slot, of the flows the cells keep alive.
        unsafe { builder.launch(linear(slots, CELL_THREADS)) }
            .map_err(|e| cuda_error("the kernel start", e))?;
        cells.device.synchronize()?;
        Ok(cells)
    }

    /// The kernels' arguments for the blood `blood` and the bile `bile` (none for a kernel which
    /// reads no blood, or no bile: 0 for its addresses) and the split step `span` in the model's
    /// time.
    fn arg(&self, blood: Option<&DeviceBlood>, bile: Option<&DeviceBlood>, span: f64) -> CellsArg {
        let stream = self.device.stream();
        let at = |b: Option<&DeviceBlood>| {
            b.map_or((0, 0, 1.0, 0, 0), |b| {
                (b.u, b.amount, b.scale, b.exchanged, b.overflow)
            })
        };
        let (u, amount, scale, exchanged, overflow) = at(blood);
        let (bile_u, bile_amount, bile_scale, bile_exchanged, bile_overflow) = at(bile);
        CellsArg {
            slots: self.flows.cells as u64,
            blood: self.shares.blood,
            bile: self.shares.bile,
            volume: self.volume,
            span,
            atol: self.model.integration_atol(self.shares),
            u,
            amount,
            scale,
            exchanged,
            word: address(&self.flows.word, stream),
            y: address(&self.y, stream),
            h: address(&self.h, stream),
            counts: address(&self.counts, stream),
            bile_u,
            bile_amount,
            bile_scale,
            bile_exchanged,
            bile_slot: (self.bile.as_ref()).map_or(0, |b| address(&b.slot, stream)),
            overflow,
            bile_overflow,
        }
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
    fn takes(&self, blood: &DeviceBlood, flows: &FlowsIn) -> bool {
        let ours = R::flows_of(flows).is_some_and(|f| Arc::ptr_eq(f, &self.flows));
        ours && blood.amount == self.amount && on_flows(blood, &self.flows)
    }

    fn takes_bile(&self, bile: Option<(&DeviceBlood, &FlowsIn)>) -> bool {
        match (bile, &self.bile) {
            (None, None) => true,
            (Some((b, f)), Some(theirs)) => {
                R::flows_of(f).is_some_and(|f| Arc::ptr_eq(f, &theirs.flows))
                    && b.amount == theirs.amount
                    && on_flows(b, &theirs.flows)
            }
            _ => false,
        }
    }

    fn step(
        &mut self,
        blood: &DeviceBlood,
        flows: &FlowsIn,
        bile: Option<(DeviceBlood, &FlowsIn)>,
        t0: f64,
        t1: f64,
    ) -> Result<(), VoxelError> {
        if !self.takes(blood, flows) {
            return Err(other_blood());
        }
        let bile = bile.as_ref().map(|(b, f)| (b, *f));
        if !self.takes_bile(bile) {
            return Err(super::other_transport());
        }
        let bile = bile.map(|(b, _)| b);
        let stream = self.device.stream().clone();
        let start = [u64::MAX, 0, 0, 0];
        (stream.memcpy_htod(&start, &mut self.counts.slice))
            .map_err(|e| cuda_error("the cells' counts to the device", e))?;
        let span = (t1 - t0) / self.model.time_unit_s;
        let arg = self.arg(Some(blood), bile, span);
        let mut time = (self.time.lock()).unwrap_or_else(|e| e.into_inner());
        time.around(&stream, || {
            let mut builder = stream.launch_builder(&self.k.couple);
            builder.arg(&arg);
            // SAFETY: the argument is the kernel's `Cells`: the blood's values and amounts, its
            // exchange's slots and the words are the transport's of the flows the cells keep
            // alive, a value per slot (the amounts and slots in single precision, which alone
            // reads them); the stored states, steps and counts the cells' own, of their sizes.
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
        let stats = &mut self.stats;
        stats.split_steps += 1;
        stats.accepted += counts[1];
        stats.rejected += counts[2];
        stats.projection = stats.projection.max(f64::from_bits(counts[3]));
        Ok(())
    }

    fn amounts(&self) -> Result<CellAmounts, VoxelError> {
        let partials = (self.partials.lock()).unwrap_or_else(|e| e.into_inner());
        let dims = self.flows.sizes.dims;
        let brick_count = reduce::brick_count(dims);
        let count = self.model.amount_count();
        let stream = self.device.stream();
        let arg = self.arg(None, None, 0.0);
        let slot = address(&self.flows.voxel_slots, stream);
        let [nx, ny, nz] = dims.map(|n| n as u64);
        let out = address(&partials, stream);
        let mut time = (self.time.lock()).unwrap_or_else(|e| e.into_inner());
        time.around(stream, || {
            let mut builder = stream.launch_builder(&self.k.amounts);
            builder
                .arg(&arg)
                .arg(&slot)
                .arg(&nx)
                .arg(&ny)
                .arg(&nz)
                .arg(&out);
            // SAFETY: the arguments are the kernel's, in number, type and order; the voxels'
            // slots hold one per voxel of the grid of `dims`, the stored states one per stored
            // state and slot, and the partials two per brick and amount.
            unsafe { builder.launch(linear(LANES * brick_count, AMOUNT_THREADS)) }
                .map(|_| ())
                .map_err(|e| cuda_error("the kernel amounts", e))
        })?;
        let parts = download(
            &self.device,
            &partials,
            0..2 * brick_count * count,
            "the cells' amounts from the device",
        )?;
        time.add()?;
        drop(time);
        let pairs = parts.as_chunks::<2>().0;
        let sum = |q: usize| {
            let bricks: Vec<Neumaier> = (0..brick_count)
                .map(|b| {
                    let [sum, c] = pairs[b * count + q];
                    Neumaier::from_parts(sum, c)
                })
                .collect();
            self.volume * tree_combine(&bricks).value()
        };
        Ok(CellAmounts {
            states: (0..count - 1).map(sum).collect(),
            coupled: vec![sum(count - 1)],
            exchanged: Vec::new(),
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
        let arg = self.arg(None, None, 0.0);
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

/// The bile's slot of each slot of the blood's flows `blood` from the voxels' slots of the bile's
/// flows `bile` ([`NONE`] for a node of the blood's graph): every tissue cell of the blood's is
/// one of the bile's, and the bile has no other.
///
/// Errors: [`VoxelError::Contract`] where the two flows have other tissue cells.
fn bile_slots<R: CellsReal>(blood: &Flows<R>, bile: &Flows<R>) -> Result<Vec<u32>, VoxelError> {
    let other = || {
        VoxelError::Contract(contracts::ContractError::Invalid(
            "the cells link the blood and the bile of one tissue: the two fields' flows have \
             other tissue cells"
                .into(),
        ))
    };
    if blood.voxel_slot.len() != bile.voxel_slot.len() {
        return Err(other());
    }
    let mut map = vec![NONE; blood.cells];
    for (&ours, &theirs) in blood.voxel_slot.iter().zip(&bile.voxel_slot) {
        match (ours, theirs) {
            (NONE, NONE) => {}
            (NONE, _) | (_, NONE) => return Err(other()),
            (ours, theirs) => map[ours as usize] = theirs,
        }
    }
    Ok(map)
}

/// The error of a step with the blood of another transport than the cells'.
fn other_blood() -> VoxelError {
    VoxelError::Contract(contracts::ContractError::Invalid(
        "the cells step with the fields of the transports they were made for".into(),
    ))
}

/// The links of `model` the kernel couples, by their places among [`CellModel::links`]: the one
/// link of the blood phase, which closes its law, and at most one link of the bile phase in the
/// same law, which does not; the cells on a CUDA device couple no other links yet.
///
/// Errors: [`VoxelError::Cells`] naming the links for any other.
pub(crate) fn device_links(model: &CellModel) -> Result<(usize, Option<usize>), VoxelError> {
    let blood: Vec<usize> = model.phase_links(Phase::Blood).map(|(l, _)| l).collect();
    let bile: Vec<usize> = model.phase_links(Phase::Bile).map(|(l, _)| l).collect();
    let fits = match (blood.as_slice(), bile.as_slice()) {
        ([b], []) => model.closes(*b),
        ([b], [c]) => model.closes(*b) && model.links[*c].law == model.links[*b].law,
        _ => false,
    };
    if !fits {
        let links: Vec<String> = (model.links.iter())
            .map(|l| format!("'{}' ({})", model.source.state_ids[l.state], l.field))
            .collect();
        return Err(VoxelError::Cells(format!(
            "the cells link {}: not yet on a CUDA device, which couples one species of the blood \
             in a conservation law and at most one of the bile in the same law; run on the CPU",
            links.join(", ")
        )));
    }
    Ok((blood[0], bile.first().copied()))
}

/// The program of the cells of `model`, its name and its defines (see the module documentation).
///
/// Errors: [`VoxelError::Cells`] for links the kernel does not couple ([`device_links`]) and for
/// a constant of the model which is not finite.
fn program(model: &CellModel) -> Result<(String, String, Vec<String>), VoxelError> {
    let ints = |values: &mut dyn Iterator<Item = usize>| -> Vec<String> {
        values.map(|v| v.to_string()).collect()
    };
    let doubles = |values: &mut dyn Iterator<Item = f64>, what: &str| {
        values
            .map(|v| literal(v, &format!("{what} of the cell model")))
            .collect::<Result<Vec<String>, String>>()
            .map_err(VoxelError::Cells)
    };
    let (blood, bile) = device_links(model)?;
    // The law of the blood's link first, the kernel's law 0, which its closing link closes.
    let first = model.links[blood].law.expect("the closing link's law");
    let laws: Vec<&Vec<(usize, f64)>> = std::iter::once(&model.laws[first].states)
        .chain(
            (model.laws.iter().enumerate())
                .filter(|&(j, _)| j != first)
                .map(|(_, l)| &l.states),
        )
        .collect();
    let mut law_start = vec![0usize];
    for law in &laws {
        law_start.push(law_start.last().unwrap() + law.len());
    }
    let terms: Vec<(usize, f64)> = laws.iter().flat_map(|l| l.iter().copied()).collect();
    let coupled = super::coupled_terms(model, blood);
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
    let mut constants = String::from(
        "\n// The cell model's constants (crates/voxel/src/cells/gpu.rs writes them).\n",
    );
    for (name, value) in [
        ("CELL_STORED_N", stored.len()),
        ("CELL_P", model.source.parameter_ids.len()),
        ("CELL_BILE", usize::from(model.bile)),
        ("CELL_FIXED_N", model.fixed.len()),
        ("CELL_LAWS", laws.len()),
        ("CELL_AMOUNTS", model.amount_count()),
        ("CELL_COUPLED_N", coupled.len()),
    ] {
        constants += &format!("constexpr int {name} = {value};\n");
    }
    // The state of the bile's linked species, -1 without a bile link.
    let bile_link = bile.map_or(-1, |l| model.links[l].state as i64);
    constants += &format!("constexpr int CELL_BILE_LINK = {bile_link};\n");
    constants += &format!(
        "constexpr double CELL_RTOL = {};\nconstexpr double CELL_LITRES_PER_UM3 = {};\n",
        literal(model.rtol, "the relative tolerance of the cell model")
            .map_err(VoxelError::Cells)?,
        literal(LITRES_PER_UM3, "litres per um^3").map_err(VoxelError::Cells)?
    );
    constants += &array("int", "CELL_STORED", &ints(&mut stored.iter().copied()));
    constants += &array(
        "int",
        "CELL_SPECIES",
        &ints(&mut model.species.iter().map(|&s| usize::from(s))),
    );
    constants += &array("int", "CELL_LAW_START", &ints(&mut law_start.into_iter()));
    constants += &array(
        "int",
        "CELL_LAW_STATE",
        &ints(&mut terms.iter().map(|&(k, _)| k)),
    );
    let w = doubles(&mut terms.iter().map(|&(_, w)| w), "a coefficient of a law")?;
    constants += &array("double", "CELL_LAW_W", &w);
    let parameters = doubles(&mut model.parameters.iter().copied(), "a parameter")?;
    constants += &array("double", "CELL_PARAMETER", &parameters);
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
        .map(|(j, _)| j);
    constants += &array(
        "int",
        "CELL_AMOUNT_STORED",
        &ints(&mut amount_stored.into_iter()),
    );
    constants += &array(
        "int",
        "CELL_COUPLED_STORED",
        &ints(&mut coupled.iter().map(|&(j, _)| j)),
    );
    let coupled_w = doubles(
        &mut coupled.iter().map(|&(_, w)| w),
        "a coefficient of the coupled law",
    )?;
    constants += &array("double", "CELL_COUPLED_W", &coupled_w);
    let program = format!("{}\n{constants}\n{REDUCE}\n{SOURCE}", model.source.code);
    let defines = vec![
        format!("-DCELL_POINT={}", model.source.point_function),
        format!("-DCELL_N={}", model.source.state_ids.len()),
        format!("-DCELL_LINK={}", model.links[blood].state),
        format!("-DCELL_MAX_STEPS={}", model.max_steps),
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
