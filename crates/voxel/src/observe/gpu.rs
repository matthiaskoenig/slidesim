//! The observation on a CUDA device ([`DeviceView`]): the CPU's ([`super::cpu`]) operation for
//! operation over the transports' and the cells' states there (`kernels/observe.cu`).
//!
//! The program is the observation's constants (its fields' porosities, the cells' coupled law in
//! the hepatocytes, the regions' boxes of voxel indices, the protocols' agents and constants; each
//! double as the hexadecimal literal of its bits), `kernels/reduce.cuh` and
//! `kernels/observe.cu`, compiled through [`CudaDevice::module`] under the name `observe-<the
//! first 16 hexadecimal digits of the SHA-256 of the program>` in the precision of the flows.
//!
//! Its arrays ([`DeviceObservation`], [`crate::cuda::memory::observe_buffers`]), made by
//! [`Observation::on_device`] (a run's before its perfusion): the host's lumen map of each phase as
//! it is, with held voxels a bit per voxel, per field the addresses of its values and fixed-point
//! amounts and its fixed point's scale (written at each snapshot), per field the amount and volume
//! of each group of its phase's map, the sums of the pieces outside the box and per fixed brick the
//! sums of each region's quantities. A snapshot ([`DeviceView`]) takes the transports of each phase
//! on the flows of their phase (the blood's and the bile's) and computes the groups' amounts and
//! volumes; its curves sum the quantities per brick on the device, a launch per region and part of
//! the quantities (each field's, the MRI's, the CT's: no kernel takes local memory however many
//! regions and fields), and combine the bricks on the host by [`tree_combine`], the CPU's shape
//! ([`crate::reduce`]), a quantity's column per task of the rayon pool; its images write level 0 of
//! the MRI and the CT into the run's one pyramid ([`crate::transport::pyramid::Pyramid::image`]).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, TryLockError};

use contracts::{Phase, Precision};
use cudarc::driver::{CudaFunction, DeviceRepr, PushKernelArg};
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use super::{Agent, ImageWeight, Observation, RegionSums, invalid, phase_index};
use crate::VoxelError;
use crate::cells::{Cells, PhaseShares};
use crate::cuda::memory::{Buffer, OBSERVE_PART, Released, observe_bytes};
use crate::cuda::{CudaDevice, REDUCE, array, cuda_error, linear, literal};
use crate::partition::one_card_slab;
use crate::reduce::{LANES, Neumaier, brick_count, tree_combine};
use crate::transport::device_plan::{FlowsIn, address, download};
use crate::transport::pyramid::LevelChunk;
use crate::transport::{PendingLevels, Transport};

/// Whether every snapshot taking the curves on a device fails: the tests' hook to fail a run in
/// its observation ([`crate::testing::fail_device_snapshots`]).
pub(crate) static FAIL_SNAPSHOTS: AtomicBool = AtomicBool::new(false);

/// The kernels of the observation, after its constants and the fixed-brick sums.
const SOURCE: &str = include_str!("../../kernels/observe.cu");

/// The threads of a block of the kernels (`observe.cu`'s `OBSERVE_THREADS`), whole warps: the
/// sums are a warp per brick.
const OBSERVE_THREADS: u32 = 256;

const _: () = assert!(OBSERVE_THREADS.is_multiple_of(32));

/// The flows and the lumen map of a phase in the kernels' arguments: `observe.cu`'s
/// `ObservePhase`, field for field, every field 8 bytes; an address of 0 for an array there is
/// none of, all 0 for a phase without fields.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct PhaseArg {
    voxel_slot: u64,
    word: u64,
    node_slot: u64,
    node_storage: u64,
    slots: u64,
    lumen_voxels: u64,
    lumen_n: u64,
    lumen_shares: u64,
    lumen_groups: u64,
    piece_voxels: u64,
    groups: u64,
    offsets: u64,
    pieces: u64,
    outside: u64,
    outside_n: u64,
    group_sums: u64,
}

/// The arguments of the kernels: `observe.cu`'s `Observe`, field for field, every field 8 bytes;
/// an address of 0 for an array there is none of.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct ObserveArg {
    nx: u64,
    ny: u64,
    nz: u64,
    y: u64,
    held: u64,
    fields: u64,
    outside_sums: u64,
    partials: u64,
    /// The blood's and the bile's.
    phases: [PhaseArg; 2],
}

// The kernels' `ObservePhase` holds 16 fields of 8 bytes, their `Observe` 8 and two phases.
const _: () = assert!(std::mem::size_of::<PhaseArg>() == 16 * 8);
const _: () = assert!(std::mem::size_of::<ObserveArg>() == 40 * 8);

// SAFETY: plain old data of the kernels' `Observe`, field for field.
unsafe impl DeviceRepr for ObserveArg {}

/// The kernels of the observation.
struct Kernels {
    /// The amount and volume of each group per field.
    groups: CudaFunction,
    /// The sums of the pieces outside the box per field.
    outside: CudaFunction,
    /// The sums of the regions' quantities per brick.
    sums: CudaFunction,
    /// The signal of each voxel in double.
    signal_values: CudaFunction,
    /// The signal of each voxel of a chunk of an image's level 0.
    signal_level: CudaFunction,
}

impl Kernels {
    /// The names of the kernels, in the order of [`Kernels::each`].
    const NAMES: [&str; 5] = ["groups", "outside", "sums", "signal_values", "signal_level"];

    /// The kernels of the program of `of` on `device` in `precision`, compiled or found.
    ///
    /// Errors: [`VoxelError::Contract`] for a constant which is not finite; [`VoxelError::Cuda`]
    /// where NVRTC or the driver fail.
    fn of(
        of: &Observation,
        device: &CudaDevice,
        precision: Precision,
    ) -> Result<Kernels, VoxelError> {
        let (name, program) = program(of)?;
        let threads = format!("-DOBSERVE_THREADS={OBSERVE_THREADS}");
        let module = device.module(&name, &program, precision, &[threads.as_str()])?;
        let [groups, outside, sums, signal_values, signal_level] =
            Kernels::NAMES.map(|n| module.function(n));
        Ok(Kernels {
            groups: groups?,
            outside: outside?,
            sums: sums?,
            signal_values: signal_values?,
            signal_level: signal_level?,
        })
    }

    /// The kernels in the order of [`Kernels::NAMES`].
    fn each(&self) -> [&CudaFunction; 5] {
        [
            &self.groups,
            &self.outside,
            &self.sums,
            &self.signal_values,
            &self.signal_level,
        ]
    }
}

/// The bytes of local memory per thread of each kernel of the program of `of` on `device` in
/// `precision`, by its name ([`Observation::kernels_local_bytes`]).
///
/// Errors: those of [`Kernels::of`]; [`VoxelError::Cuda`] where the driver fails.
pub(super) fn kernels_local_bytes(
    of: &Observation,
    device: &CudaDevice,
    precision: Precision,
) -> Result<Vec<(String, i32)>, VoxelError> {
    let k = Kernels::of(of, device, precision)?;
    (Kernels::NAMES.iter().zip(k.each()))
        .map(|(name, f)| {
            let bytes = f.local_size_bytes();
            bytes
                .map(|b| (name.to_string(), b))
                .map_err(|e| cuda_error(&format!("the local memory of the kernel {name}"), e))
        })
        .collect()
}

/// The parts of a phase's lumen map in the map's buffer: the voxels with lumen, their shares, their
/// groups, the groups' voxels, their pieces' starts, the pieces, those outside the box.
const PHASE_PARTS: usize = 7;

/// The parts of the lumen maps' buffer: the blood's map's, the bile's map's, the held voxels.
const MAP_PARTS: usize = 2 * PHASE_PARTS + 1;

/// The parts of the sums' buffer: the groups' of the blood's map, of the bile's, those of the
/// pieces outside the box, the bricks'.
const SUM_PARTS: usize = 4;

/// The starts of parts of `lengths` values one after the other, each at least one value, and
/// their total.
fn starts<const N: usize>(lengths: [usize; N]) -> ([usize; N], usize) {
    let mut at = 0;
    let starts = lengths.map(|n| {
        let start = at;
        at += n.max(1);
        start
    });
    (starts, at)
}

/// The arrays and kernels of an observation on a CUDA device, for the flows it was made for
/// ([`super::Observation::at`]): a buffer each of the lumen map, the fields' addresses and the
/// sums ([`crate::cuda::memory::observe_buffers`]), so the pool rounds each once.
pub(super) struct DeviceObservation {
    /// The device.
    device: CudaDevice,
    /// The kernels.
    k: Kernels,
    /// The lumen maps and the held voxels, one after the other from [`MAP_PARTS`]' starts: per
    /// phase, the blood's and the bile's, the voxels with lumen ascending, the share of each (a
    /// `float`'s bits) and its group, the voxels holding pieces (a group each), where each group's
    /// pieces start and the end of the last, the pieces of the groups, those outside the box; then
    /// a bit per voxel set for a held one (one word unread without held voxels).
    map: Buffer<u32>,
    /// Where each part of `map` starts.
    map_starts: [usize; MAP_PARTS],
    /// Per field the addresses of its values and its amounts and its scale, written at each
    /// snapshot: held by a snapshot while it lives, one at a time.
    fields: Mutex<Buffer<u64>>,
    /// The sums, one after the other from [`SUM_PARTS`]' starts: per phase, per field of the
    /// phase and group of its map the amount and the volume of its pieces; per field the
    /// compensated sums of the amount and the volume of the pieces outside the box, per brick,
    /// region and quantity a compensated sum.
    sums: Buffer<f64>,
    /// Where each part of `sums` starts.
    sum_starts: [usize; SUM_PARTS],
    /// Per phase the voxels with lumen, the groups, the pieces outside the box and the fields.
    counts: [[usize; 4]; 2],
    /// Whether the problem has held voxels.
    with_held: bool,
    /// The precision of the program, that of the flows it observes.
    precision: Precision,
    /// The device memory of the buffers given back when they are dropped: the last field.
    _released: Released,
}

impl std::fmt::Debug for DeviceObservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceObservation")
            .field("device", &self.device)
            .field("counts", &self.counts)
            .finish()
    }
}

impl DeviceObservation {
    /// The arrays and kernels of `of` on `device` in `precision` ([`Observation::on_device`]): its
    /// program compiled (or found), checked against the free memory ([`observe_bytes`]) before its
    /// lumen map and held voxels are uploaded and its sums allocated.
    ///
    /// Errors: [`VoxelError::Capacity`] naming card 0 where the grid, the one card's slab,
    /// passes the 32-bit positions inside a slab ([`crate::partition::SLAB_VOXELS_MAX`]);
    /// [`VoxelError::Contract`] for a constant which is not finite; [`VoxelError::Memory`]
    /// where they do not fit; [`VoxelError::Cuda`] where NVRTC or the driver fail.
    pub(super) fn new(
        of: &Observation,
        device: &CudaDevice,
        precision: Precision,
    ) -> Result<DeviceObservation, VoxelError> {
        // The voxels by their positions inside the card's slab, the whole grid on one card.
        let slab = one_card_slab(of.grid.dims)?;
        let device = device.clone();
        let k = Kernels::of(of, &device, precision)?;
        device.ensure_fits(OBSERVE_PART, observe_bytes(&of.device_sizes()))?;
        let (free, held) = (device.free_memory()?, device.live_bytes());
        let held_bits: Vec<u32> = if of.held.is_empty() {
            Vec::new()
        } else {
            let mut words = vec![0u32; of.held.len().div_ceil(32)];
            for (v, &tag) in of.held.iter().enumerate() {
                if tag != 0 {
                    words[v / 32] |= 1 << (v % 32);
                }
            }
            words
        };
        let fields = of.fields.len();
        let brick_count = brick_count(of.grid.dims);
        let q = of.quantities();
        let local = |voxels: &[u64]| -> Vec<u32> {
            (voxels.par_iter())
                .map(|&v| slab.local(v).expect("a voxel of the card's slab"))
                .collect()
        };
        let maps = [Phase::Blood, Phase::Bile].map(|phase| of.lumen(phase));
        let located: Vec<[Vec<u32>; 3]> = (maps.iter())
            .map(|lumen| {
                let shares = lumen.lumen_shares().iter().map(|s| s.to_bits()).collect();
                [
                    local(lumen.lumen_voxels()),
                    shares,
                    local(lumen.piece_voxels()),
                ]
            })
            .collect();
        // The buffers in the order of `observe_buffers`.
        let mut parts: Vec<&[u32]> = Vec::with_capacity(MAP_PARTS);
        for (lumen, [voxels, shares, piece_voxels]) in maps.iter().zip(&located) {
            parts.extend([
                voxels.as_slice(),
                shares,
                lumen.voxel_groups(),
                piece_voxels,
                lumen.offsets(),
                lumen.pieces(),
                lumen.outside(),
            ]);
        }
        parts.push(&held_bits);
        let parts: [&[u32]; MAP_PARTS] = parts.try_into().expect("the parts of the maps");
        let (map_starts, total) = starts(parts.map(<[u32]>::len));
        let mut values = vec![0u32; total];
        for (part, &start) in parts.iter().zip(&map_starts) {
            values[start..start + part.len()].copy_from_slice(part);
        }
        let map = Buffer::from_host(&device, &values)?;
        let counts = [Phase::Blood, Phase::Bile].map(|phase| {
            let lumen = of.lumen(phase);
            let fields = of.fields.iter().filter(|f| f.phase == phase).count();
            [
                lumen.lumen_voxels().len(),
                lumen.groups(),
                lumen.outside().len(),
                fields,
            ]
        });
        let fields_buffer = Buffer::zeros(&device, 3 * fields)?;
        let (sum_starts, total) = starts([
            2 * counts[0][1] * counts[0][3],
            2 * counts[1][1] * counts[1][3],
            4 * fields,
            2 * brick_count * of.regions.len() * q,
        ]);
        let sums = Buffer::zeros(&device, total)?;
        device.synchronize()?;
        log::info!(
            "voxel run: the observation's arrays on the device: {} bytes held, the device's free \
             memory {} bytes less",
            device.live_bytes() - held,
            free.saturating_sub(device.free_memory()?)
        );
        Ok(DeviceObservation {
            k,
            map,
            map_starts,
            fields: Mutex::new(fields_buffer),
            sums,
            sum_starts,
            counts,
            with_held: !held_bits.is_empty(),
            precision,
            device: device.clone(),
            _released: Released(device),
        })
    }
}

/// An observation's snapshot of states on a CUDA device ([`super::Snapshot`]).
pub(super) struct DeviceView<'a> {
    /// The observation.
    of: &'a Observation,
    /// The flows of the transports, where the observation takes the curves.
    flows: Option<&'a FlowsIn>,
    /// The observation's arrays on the device, held for the snapshot, and the kernels'
    /// arguments, where it takes the curves.
    observed: Option<Observed<'a>>,
}

/// The observation's arrays a snapshot holds and the kernels' arguments.
struct Observed<'a> {
    /// The arrays and kernels.
    on: &'a DeviceObservation,
    /// The addresses of the fields' values, held while the snapshot lives.
    _fields: MutexGuard<'a, Buffer<u64>>,
    /// The kernels' arguments.
    arg: ObserveArg,
}

impl<'a> DeviceView<'a> {
    /// The snapshot of `of` over the transports `transports` (one per field of the study in
    /// their order where it takes the curves, each on the flows of its field's phase, the
    /// blood's or the bile's) and the cells `cells` (on the blood's flows), all on a CUDA device:
    /// where it takes the curves, its arrays made at the first (for the transports' flows), the
    /// addresses of the fields' values written and the amounts and volumes of the groups of each
    /// phase's lumen map computed, after the steps queued.
    ///
    /// Errors: [`VoxelError::Contract`] for transports other than one per field where it takes
    /// the curves, transports of a phase or cells on other flows than each other's or than those
    /// it made its arrays for, and a snapshot while another lives; those of
    /// [`DeviceObservation::new`]; [`VoxelError::Cuda`] where a copy or a launch fails.
    pub(super) fn new(
        of: &'a Observation,
        transports: &[&'a Transport],
        cells: Option<&'a Cells>,
    ) -> Result<DeviceView<'a>, VoxelError> {
        let bloods: Vec<_> = (transports.iter())
            .map(|t| t.device_blood().expect("transports on a device"))
            .collect();
        // The flows of each phase: those of its fields' transports (a field the observation does
        // not know of the blood's, which the checks of the curves below refuse).
        let phase_of = |id: &str| {
            (of.fields.iter())
                .find(|f| f.id == id)
                .map_or(Phase::Blood, |f| f.phase)
        };
        let mut flows: [Option<&'a FlowsIn>; 2] = [None, None];
        for (t, (_, f)) in transports.iter().zip(&bloods) {
            let p = phase_index(phase_of(t.field()));
            match flows[p] {
                None => flows[p] = Some(*f),
                Some(g) if g.same(f) => {}
                Some(_) => {
                    return Err(invalid(
                        "the observation takes the transports of a phase on the same flows of a \
                         CUDA device"
                            .into(),
                    ));
                }
            }
        }
        let cells = cells.map(|c| c.on_device().expect("cells on a device"));
        if let (Some(cells), Some(flows)) = (cells, flows[0])
            && cells.states_address().1 != flows.arrays().voxel_slots
        {
            return Err(invalid(
                "the observation takes cells on the flows of its transports of the blood".into(),
            ));
        }
        let mut view = DeviceView {
            of,
            flows: flows[0].or(flows[1]),
            observed: None,
        };
        if !of.takes_curves() {
            return Ok(view);
        }
        let ids: Vec<&str> = transports.iter().map(|t| t.field()).collect();
        let expected: Vec<&str> = of.fields.iter().map(|f| f.id.as_str()).collect();
        if ids != expected {
            return Err(invalid(format!(
                "the observation takes a transport per field of the study, {expected:?}, got \
                 {ids:?}"
            )));
        }
        if FAIL_SNAPSHOTS.load(Ordering::Relaxed) {
            return Err(VoxelError::Cuda(
                "the observation's snapshot on the device fails as the tests asked".into(),
            ));
        }
        let on = of.device.get().ok_or_else(|| {
            invalid(
                "the observation's arrays are not on the device (Observation::on_device)".into(),
            )
        })?;
        for flows in flows.iter().flatten() {
            if !on.device.same(flows.device()) || on.precision != flows.precision() {
                return Err(invalid(
                    "the observation's arrays are on another device or in another precision \
                     than the transports"
                        .into(),
                ));
            }
        }
        let mut fields = match on.fields.try_lock() {
            Ok(fields) => fields,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => {
                return Err(invalid(
                    "the observation takes one snapshot at a time on a CUDA device".into(),
                ));
            }
        };
        let stream = on.device.stream();
        let addresses: Vec<u64> = (bloods.iter())
            .flat_map(|(blood, _)| [blood.u, blood.amount, blood.scale.to_bits()])
            .collect();
        (stream.memcpy_htod(&addresses, &mut fields.slice))
            .map_err(|e| cuda_error("the fields' addresses to the device", e))?;
        let [nx, ny, nz] = of.grid.dims.map(|n| n as u64);
        let (map_at, sums_at) = (address(&on.map, stream), address(&on.sums, stream));
        let map = |k: usize| map_at + 4 * on.map_starts[k] as u64;
        let sum = |k: usize| sums_at + 8 * on.sum_starts[k] as u64;
        let phase = |p: usize| -> PhaseArg {
            let Some(flows) = flows[p] else {
                return PhaseArg::default();
            };
            let arrays = flows.arrays();
            let [lumen_n, groups, outside_n, _] = on.counts[p].map(|n| n as u64);
            let part = |k: usize| map(p * PHASE_PARTS + k);
            PhaseArg {
                voxel_slot: arrays.voxel_slots,
                word: arrays.word,
                node_slot: arrays.node_slots,
                node_storage: arrays.node_storage,
                slots: arrays.slots,
                lumen_voxels: part(0),
                lumen_n,
                lumen_shares: part(1),
                lumen_groups: part(2),
                piece_voxels: part(3),
                groups,
                offsets: part(4),
                pieces: part(5),
                outside: part(6),
                outside_n,
                group_sums: sum(p),
            }
        };
        let arg = ObserveArg {
            nx,
            ny,
            nz,
            y: cells.map_or(0, |c| c.states_address().0),
            held: if on.with_held {
                map(2 * PHASE_PARTS)
            } else {
                0
            },
            fields: address(&fields, stream),
            outside_sums: sum(2),
            partials: sum(3),
            phases: [phase(0), phase(1)],
        };
        for (p, [_, groups, _, fields]) in on.counts.iter().enumerate() {
            let threads = groups * fields;
            if threads == 0 {
                continue;
            }
            let p = p as u32;
            let mut builder = stream.launch_builder(&on.k.groups);
            builder.arg(&arg).arg(&p);
            // SAFETY: the argument is the kernels' `Observe`: the flows' arrays of the transports
            // of each phase borrowed for the snapshot, the observation's own of their sizes (a
            // pair of amount and volume per field of the phase and group of its map), the fields'
            // addresses of a value and a fixed-point amount buffer per slot each and the bits of
            // the fixed point's scale; `p` a phase with fields.
            unsafe { builder.launch(linear(threads, OBSERVE_THREADS)) }
                .map_err(|e| cuda_error("the kernel groups", e))?;
        }
        view.observed = Some(Observed {
            on,
            _fields: fields,
            arg,
        });
        Ok(view)
    }

    /// The observation's arrays and the kernels' arguments.
    fn observed(&self) -> &Observed<'a> {
        self.observed
            .as_ref()
            .expect("a snapshot taking the curves")
    }

    /// The sums now ([`super::Snapshot::sums`]): none where the observation takes no curves.
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch or a copy fails.
    pub(super) fn sums(&self) -> Result<RegionSums, VoxelError> {
        let Some(Observed { on, arg, .. }) = &self.observed else {
            return Ok(RegionSums::default());
        };
        let of = self.of;
        let stream = on.device.stream();
        let fields = of.fields.len();
        let mut builder = stream.launch_builder(&on.k.outside);
        builder.arg(arg);
        // SAFETY: as the groups' launch ([`DeviceView::new`]): four sums per field.
        unsafe { builder.launch(linear(fields, OBSERVE_THREADS)) }
            .map_err(|e| cuda_error("the kernel outside", e))?;
        let brick_count = brick_count(of.grid.dims);
        // The parts of the quantities (`observe.cu`'s `OBS_PARTS`): each field's, the MRI's and
        // the CT's, a launch each per region, so a thread's sums do not grow with the fields.
        let parts = fields + usize::from(of.mri.is_some()) + usize::from(of.ct.is_some());
        for r in 0..of.regions.len() as u32 {
            for p in 0..parts as u32 {
                let mut builder = stream.launch_builder(&on.k.sums);
                builder.arg(arg).arg(&r).arg(&p);
                // SAFETY: as the groups' launch, `r` a region and `p` a part of its quantities: a
                // warp per brick, two values per brick, region and quantity of the part in the
                // partials.
                unsafe { builder.launch(linear(LANES * brick_count, OBSERVE_THREADS)) }
                    .map_err(|e| cuda_error("the kernel sums", e))?;
            }
        }
        let what = "the observation's sums from the device";
        let [_, _, outside_at, partials_at] = on.sum_starts;
        let outside = download(
            &on.device,
            &on.sums,
            outside_at..outside_at + 4 * fields,
            what,
        )?;
        let n = of.regions.len() * of.quantities();
        let partials = partials_at..partials_at + 2 * brick_count * n;
        let parts = download(&on.device, &on.sums, partials, what)?;
        // Each quantity's column of bricks combined on its own, the columns on the threads of
        // the rayon pool (some 20 ms on one thread for 24 columns of the 51 597 bricks of 100
        // um, at each of a run's stops).
        let sums: Vec<Neumaier> = (0..n)
            .into_par_iter()
            .map(|k| {
                let column: Vec<Neumaier> = (0..brick_count)
                    .map(|b| {
                        Neumaier::from_parts(parts[2 * (b * n + k)], parts[2 * (b * n + k) + 1])
                    })
                    .collect();
                tree_combine(&column)
            })
            .collect();
        let outside: Vec<[Neumaier; 2]> = (outside.chunks(4))
            .map(|s| {
                [
                    Neumaier::from_parts(s[0], s[1]),
                    Neumaier::from_parts(s[2], s[3]),
                ]
            })
            .collect();
        Ok(RegionSums {
            regions: sums,
            outside,
        })
    }

    /// Launches the kernel `signal_level` for the MRI (`mri`) or the CT of the voxels of the
    /// chunk `chunk` of an image's level 0 into the `float`s at the device address `level`.
    ///
    /// Errors: [`VoxelError::Cuda`] where the launch fails.
    fn signal_level(&self, mri: bool, chunk: &LevelChunk, level: u64) -> Result<(), VoxelError> {
        let Observed { on, arg, .. } = self.observed();
        let mri = u64::from(mri);
        let mut builder = on.device.stream().launch_builder(&on.k.signal_level);
        builder.arg(arg).arg(chunk).arg(&mri).arg(&level);
        // SAFETY: the arguments are the kernel's, in number, type and order; `arg` as the groups'
        // launch, `chunk` of the grid's level 0, and `level` holds a value of each of its voxels.
        unsafe { builder.launch(linear(chunk.values(), OBSERVE_THREADS)) }
            .map(|_| ())
            .map_err(|e| cuda_error("the kernel signal_level", e))
    }

    /// The MRI signal (`mri`) or the CT attenuation of every voxel in double
    /// ([`super::Snapshot::signals`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where the allocation, the launch or the copy fails.
    pub(super) fn signal_values(&self, mri: bool) -> Result<Vec<f64>, VoxelError> {
        let on = self.observed().on;
        let voxels = self.of.grid.len();
        let values: Buffer<f64> = Buffer::zeros(&on.device, voxels)?;
        let Observed { arg, .. } = self.observed();
        let (n, mri, out) = (
            voxels as u64,
            u64::from(mri),
            address(&values, on.device.stream()),
        );
        let mut builder = on.device.stream().launch_builder(&on.k.signal_values);
        builder.arg(arg).arg(&n).arg(&mri).arg(&out);
        // SAFETY: the arguments are the kernel's, in number, type and order; `arg` as the groups'
        // launch, and `out` holds a double per voxel of the grid.
        unsafe { builder.launch(linear(voxels, OBSERVE_THREADS)) }
            .map_err(|e| cuda_error("the kernel signal_values", e))?;
        download(
            &on.device,
            &values,
            0..voxels,
            "the signals from the device",
        )
    }

    /// The levels from `first` on of the image of the MRI signal (`mri`) or the CT attenuation,
    /// level 0 written into the run's one pyramid, plain ([`super::Snapshot::images`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where a launch, the copy or a host buffer's allocation fails.
    pub(super) fn image(&self, mri: bool, first: usize) -> Result<PendingLevels, VoxelError> {
        let flows = self
            .flows
            .expect("the flows of a snapshot taking the curves");
        // A signal is plain: no share of the tissue weighs it.
        let plain = PhaseShares {
            blood: 0.0,
            bile: 0.0,
        };
        (flows.pyramid()).image(ImageWeight::Plain, plain, first, |level, chunk| {
            self.signal_level(mri, chunk, level)
        })
    }
}

/// The program of the observation `of`: its name and its source (see the module documentation).
///
/// Errors: [`VoxelError::Contract`] for a constant which is not finite (the study's checks
/// refuse one).
fn program(of: &Observation) -> Result<(String, String), VoxelError> {
    let ints = |values: &mut dyn Iterator<Item = i64>| -> Vec<String> {
        values.map(|v| v.to_string()).collect()
    };
    // The study's checks refuse a protocol or a region which is not finite: a constant which is
    // not is an observation the contract does not allow.
    let number = |v: f64| literal(v, "a constant of the observation").map_err(invalid);
    let doubles = |values: &mut dyn Iterator<Item = f64>| {
        values
            .map(number)
            .collect::<Result<Vec<String>, VoxelError>>()
    };
    let mut c = String::from(
        "\n// The observation's constants (crates/voxel/src/observe/gpu.rs writes them).\n",
    );
    let cells_porosity = of.cells.as_ref().map_or(0.0, |cells| cells.porosity);
    // Per field whether the region curves hold its amount in the cells, its first quantity, and
    // the terms of its amount in the cells in compressed rows.
    let (mut first, mut in_cells_start) = (vec![0i64], vec![0i64]);
    let mut in_cells: Vec<(usize, f64)> = Vec::new();
    for field in &of.fields {
        let terms = field.cells.as_deref().unwrap_or_default();
        in_cells.extend_from_slice(terms);
        in_cells_start.push(in_cells.len() as i64);
        let count = if field.cells.is_some() { 6 } else { 4 };
        first.push(first.last().unwrap() + count);
    }
    for (name, value) in [
        ("OBS_FIELDS", of.fields.len() as i64),
        ("OBS_REGIONS", of.regions.len() as i64),
        ("OBS_Q", of.quantities() as i64),
        ("OBS_TREES", i64::from(of.held.is_empty())),
        ("OBS_MRI", i64::from(of.mri.is_some())),
        ("OBS_CT", i64::from(of.ct.is_some())),
    ] {
        c += &format!("constexpr int {name} = {value};\n");
    }
    c += &format!(
        "constexpr double OBS_VOLUME = {};\nconstexpr double OBS_CELLS_POROSITY = {};\n\
         constexpr double OBS_BILE = {};\n",
        number(of.grid.voxel_volume_um3())?,
        number(cells_porosity)?,
        number(of.bile_share)?
    );
    c += &array(
        "double",
        "OBS_POROSITY",
        &doubles(&mut of.fields.iter().map(|f| f.porosity))?,
    );
    // Each field's phase and its place among its phase's fields, and the fields of each phase.
    let phases: Vec<usize> = of.fields.iter().map(|f| phase_index(f.phase)).collect();
    let in_phase = (phases.iter().enumerate())
        .map(|(f, &p)| phases[..f].iter().filter(|&&q| q == p).count() as i64);
    c += &array(
        "int",
        "OBS_PHASE",
        &ints(&mut phases.iter().map(|&p| p as i64)),
    );
    c += &array("int", "OBS_IN_PHASE", &ints(&mut in_phase.into_iter()));
    // The fields of each phase as constants of the compiler, so that the code of a phase without
    // fields is left out.
    for (p, name) in ["OBS_BLOOD_FIELDS", "OBS_BILE_FIELDS"].iter().enumerate() {
        let n = phases.iter().filter(|&&q| q == p).count();
        c += &format!("constexpr int {name} = {n};\n");
    }
    c += &array(
        "int",
        "OBS_FIELD_CELLS",
        &ints(&mut of.fields.iter().map(|f| i64::from(f.cells.is_some()))),
    );
    c += &array("int", "OBS_FIELD_FIRST", &ints(&mut first.into_iter()));
    c += &array(
        "int",
        "OBS_IN_CELLS_START",
        &ints(&mut in_cells_start.into_iter()),
    );
    c += &array(
        "int",
        "OBS_IN_CELLS_J",
        &ints(&mut in_cells.iter().map(|&(j, _)| j as i64)),
    );
    c += &array(
        "double",
        "OBS_IN_CELLS_W",
        &doubles(&mut in_cells.iter().map(|&(_, w)| w))?,
    );
    let boxes = (0..of.regions.len()).flat_map(|r| {
        let b = of.regions.index_box(r);
        [
            b[0].start, b[1].start, b[2].start, b[0].end, b[1].end, b[2].end,
        ]
    });
    c += &array("u32", "OBS_BOX", &ints(&mut boxes.map(|i| i as i64)));
    let none: (f64, Vec<Agent>) = (0.0, Vec::new());
    let agents = |prefix: &str, agents: &[Agent], second: bool| -> Result<String, VoxelError> {
        let mut c = format!("constexpr int {prefix}_N = {};\n", agents.len());
        c += &array(
            "int",
            &format!("{prefix}_FIELD"),
            &ints(&mut agents.iter().map(|a| a.field as i64)),
        );
        c += &array(
            "int",
            &format!("{prefix}_CELL"),
            &ints(&mut agents.iter().map(|a| a.cell.map_or(-1, |j| j as i64))),
        );
        let first = if second { "R1" } else { "K" };
        c += &array(
            "double",
            &format!("{prefix}_{first}"),
            &doubles(&mut agents.iter().flat_map(|a| a.first))?,
        );
        if second {
            c += &array(
                "double",
                &format!("{prefix}_R2S"),
                &doubles(&mut agents.iter().flat_map(|a| a.second))?,
            );
        }
        Ok(c)
    };
    match &of.mri {
        Some((m, list)) => {
            c += &agents("OBS_MRI", list, true)?;
            for (name, value) in [
                ("OBS_M0", m.m0),
                ("OBS_SIN_A", m.sin_a),
                ("OBS_COS_A", m.cos_a),
                ("OBS_TR", m.tr),
                ("OBS_TE", m.te),
                ("OBS_R1_0", m.r1_0),
                ("OBS_R2S_0", m.r2s_0),
            ] {
                c += &format!("constexpr double {name} = {};\n", number(value)?);
            }
        }
        None => {
            c += &agents("OBS_MRI", &none.1, true)?;
            for name in [
                "OBS_M0",
                "OBS_SIN_A",
                "OBS_COS_A",
                "OBS_TR",
                "OBS_TE",
                "OBS_R1_0",
                "OBS_R2S_0",
            ] {
                c += &format!("constexpr double {name} = 0.0;\n");
            }
        }
    }
    let (hu0, list) = match &of.ct {
        Some((hu0, list)) => (*hu0, list.as_slice()),
        None => (none.0, none.1.as_slice()),
    };
    c += &agents("OBS_CT", list, false)?;
    c += &format!("constexpr double OBS_HU0 = {};\n", number(hu0)?);
    let program = format!("{c}\n{REDUCE}\n{SOURCE}");
    let mut hash = Sha256::new();
    hash.update(program.as_bytes());
    let digest: String = (hash.finalize().iter().take(8))
        .map(|b| format!("{b:02x}"))
        .collect();
    Ok((format!("observe-{digest}"), program))
}
