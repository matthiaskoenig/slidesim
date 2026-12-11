//! The coupled step of one voxel's cell model over a split step ([`couple`]), the reference the
//! CUDA kernel repeats operation for operation.
//!
//! The cell model of a voxel holds the voxel's amount of each linked field in the field's phase as
//! the linked species ([`CellModel::links`]), `y[link] = A / volume`: the model's amounts are in
//! units of the voxel's volume, its compartments the voxel's phases in those units
//! ([`CellModel::point`]). Before the step the total `T_j` of every conservation law of the model
//! is taken in double, each linked species' term from its field's amount in double; after the
//! integration each species below 0 goes to 0, each law is projected back onto its total by
//! scaling its states but its closing link, each link that does not close its law takes the
//! model's species as the projection leaves it, `A_l' = volume y[l]`, and the closing link `c` of
//! each law ([`crate::cells::CellLaw::closing`]) what the law leaves for it: `A_c' = volume (T -
//! sum_{k in law, k != c} w_k y_k) / w_c`, `volume T y_c / s >= 0` up to rounding. So the voxel's
//! total of each law is exact by construction to the rounding of double, and the exchange with
//! each field is `A - A'`. In single precision the cell
//! model's states and the fields' concentrations are `float`s: the register of each field's
//! voxel keeps what the rounding of the concentration leaves out of its amount, and the totals do
//! not see the rounding of `A / volume` to the integrator's input, so a voxel's total closes in
//! single as in double.

use std::fmt;
use std::sync::Arc;

use contracts::{Phase, Precision};
use sbmlsim_c::Library;

use super::{CellModel, PhaseShares};
use crate::VoxelError;

/// The types [`CellReal`] is for, and no others.
mod sealed {
    /// A floating type of a host build of the cell model.
    pub trait Sealed {}

    impl Sealed for f64 {}

    impl Sealed for f32 {}
}

/// The floating type `REAL` of a host build of the cell model, `f64` or `f32` alone: the type
/// [`HostIntegrator`] calls the build's C function with, so another crate cannot implement it.
///
/// ```compile_fail,E0277
/// use contracts::{Phase, Precision};
/// use voxel::cells::coupling::CellReal;
///
/// #[derive(Clone, Copy, Default, PartialEq, PartialOrd)]
/// struct Mine(f64);
///
/// impl From<Mine> for f64 {
///     fn from(value: Mine) -> f64 {
///         value.0
///     }
/// }
///
/// impl CellReal for Mine {
///     const PRECISION: Precision = Precision::Double;
///
///     fn of(value: f64) -> Mine {
///         Mine(value)
///     }
/// }
/// ```
pub trait CellReal:
    sealed::Sealed + Copy + Default + PartialOrd + Send + Sync + Into<f64> + 'static
{
    /// The precision of the build.
    const PRECISION: Precision;

    /// The value of the type nearest `value`.
    fn of(value: f64) -> Self;
}

impl CellReal for f64 {
    const PRECISION: Precision = Precision::Double;

    fn of(value: f64) -> f64 {
        value
    }
}

impl CellReal for f32 {
    const PRECISION: Precision = Precision::Single;

    fn of(value: f64) -> f32 {
        value as f32
    }
}

/// `<prefix>rodas3_host` of a host build with `REAL` `R`
/// ([`sbmlsim_c::CudaSource::host_function`]): `n`, `t0`, `t1`, the states, the parameters, the
/// steps, the status, the step attempts, `rtol`, `atol` and the most step attempts.
type HostRodas3<R> =
    unsafe extern "C" fn(i64, R, R, *mut R, *const R, *mut R, *mut i32, *mut i32, R, R, i32);

/// The integrator of a cell model on the host: the loop over the points of its CUDA source
/// ([`sbmlsim_c::CudaSource::host_function`]) compiled with `REAL` `R`
/// ([`CellModel::host_library`]), called for one point at a time.
#[derive(Clone)]
pub struct HostIntegrator<R: CellReal> {
    /// The library, which the function lives in.
    _library: Arc<Library>,
    /// The loop over the points.
    rodas3: HostRodas3<R>,
    /// The states of a point.
    states: usize,
    /// The parameters of a point.
    parameters: usize,
}

impl<R: CellReal> fmt::Debug for HostIntegrator<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostIntegrator")
            .field("precision", &R::PRECISION)
            .field("states", &self.states)
            .field("parameters", &self.parameters)
            .finish()
    }
}

/// The end of one point's integration: its status (0 at `t1`, 1 where its step fell below
/// `1e-10` of the interval, 2 where it made the most step attempts) and its step attempts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Integrated {
    /// The status.
    pub status: i32,
    /// The accepted step attempts.
    pub accepted: u64,
    /// The rejected step attempts.
    pub rejected: u64,
}

impl<R: CellReal> HostIntegrator<R> {
    /// The integrator of `model`, its source built on the host in the precision of `R`.
    ///
    /// Errors: [`VoxelError::Cells`] where the build fails or the library lacks the function.
    pub fn new(model: &CellModel) -> Result<HostIntegrator<R>, VoxelError> {
        let library = model.host_library(R::PRECISION)?;
        // SAFETY: the signature the source writes for its loop over the points with `REAL` `R`
        // (`f64` or `f32`, the sealed `CellReal`), the library built with it and kept as long as
        // the function
        let rodas3 = unsafe { library.symbol::<HostRodas3<R>>(&model.source.host_function) }
            .map_err(|e| VoxelError::Cells(e.to_string()))?;
        Ok(HostIntegrator {
            _library: library,
            rodas3,
            states: model.source.state_ids.len(),
            parameters: model.source.parameter_ids.len(),
        })
    }

    /// Integrates the states `y` of one point of the parameters `p` from `t0` to `t1` in the
    /// model's time, starting with the step `h` (0 for an estimate), which becomes the step its
    /// next interval starts with; at `rtol` and `atol` with at most `max_steps` step attempts.
    ///
    /// # Panics
    ///
    /// Where `y` or `p` is not of the sizes of the model's point.
    #[allow(clippy::too_many_arguments)]
    pub fn integrate(
        &self,
        [t0, t1]: [R; 2],
        y: &mut [R],
        p: &[R],
        h: &mut R,
        rtol: R,
        atol: R,
        max_steps: i32,
    ) -> Integrated {
        assert_eq!(y.len(), self.states, "the states of a point");
        assert_eq!(p.len(), self.parameters, "the parameters of a point");
        let (mut status, mut steps) = (0i32, [0i32; 2]);
        // SAFETY: the arrays of one point (`n = 1`), of the sizes of the source, checked above
        unsafe {
            (self.rodas3)(
                1,
                t0,
                t1,
                y.as_mut_ptr(),
                p.as_ptr(),
                h,
                &mut status,
                steps.as_mut_ptr(),
                rtol,
                atol,
                max_steps,
            );
        }
        Integrated {
            status,
            accepted: steps[0] as u64,
            rejected: steps[1] as u64,
        }
    }
}

/// What the coupling of a voxel reads of the voxel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Voxel<'a> {
    /// The voxel's tissue fraction.
    pub tissue: f32,
    /// The shares of the tissue's phases: the blood's the porosity of the fields of the blood
    /// phase.
    pub shares: PhaseShares,
    /// The volume of a voxel in um^3.
    pub volume: f64,
    /// The storage in um^3 of the voxel's cell in the transport of a field of each phase
    /// ([`crate::transport::TransportPlan::storage`]), the blood's and the bile's: its blood
    /// volume `shares.blood * tissue * volume` and its bile volume `shares.bile * tissue *
    /// volume` (0 where the cells link no field of the bile phase).
    pub storage: [f64; 2],
    /// The values of the mapped parameters in the voxel ([`CellModel::mapped_at`] of its map),
    /// one per mapped parameter; none where the model has none.
    pub mapped: &'a [f64],
}

/// What the coupling of a voxel changes of a linked field: its concentration and register.
#[derive(Debug)]
pub struct LinkState<'a, R> {
    /// The concentration of the field in the voxel's phase in mM.
    pub u: &'a mut R,
    /// The register: in single precision the amount in mM um^3 the rounding of `u` to `REAL`
    /// left out; 0 in double.
    pub register: &'a mut f64,
}

/// What the coupling of a voxel changes: its linked fields and its cell.
#[derive(Debug)]
pub struct CellState<'a, R> {
    /// The voxel's linked fields, one per link of the model ([`CellModel::links`]), in their
    /// order.
    pub links: Vec<LinkState<'a, R>>,
    /// The stored states of the cell ([`CellModel::stored`]), in the model's units.
    pub stored: &'a mut [R],
    /// The step of the cell in the model's time, 0 for an estimate.
    pub h: &'a mut R,
}

/// The working arrays of [`couple`] for the cells of a model, which a block of cells allocates
/// once: the parameters of a point, its states, the totals of the laws, the linked fields'
/// amounts and the link of each state.
#[derive(Debug, Clone)]
pub struct CellScratch<R> {
    /// The parameters of the point.
    p: Vec<R>,
    /// The states of the point.
    y: Vec<R>,
    /// The total of each law, in the order of [`CellModel::laws`].
    totals: Vec<f64>,
    /// The amount of each linked field in the voxel before the step, in mM um^3.
    amounts: Vec<f64>,
    /// Per state the link it is, by its place among [`CellModel::links`].
    link_of: Vec<Option<usize>>,
}

impl<R: CellReal> CellScratch<R> {
    /// The working arrays of the cells of `model`.
    pub fn new(model: &CellModel) -> CellScratch<R> {
        let n = model.source.state_ids.len();
        let mut link_of = vec![None; n];
        for (l, link) in model.links.iter().enumerate() {
            link_of[link.state] = Some(l);
        }
        CellScratch {
            p: vec![R::default(); model.source.parameter_ids.len()],
            y: vec![R::default(); n],
            totals: vec![0.0; model.laws.len()],
            amounts: vec![0.0; model.links.len()],
            link_of,
        }
    }
}

/// The end of the coupled step of a voxel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coupled {
    /// The status of the integration: 0 at the end of the split step, 1 where its step fell
    /// below `1e-10` of the interval, 2 where it made the most step attempts
    /// ([`CellModel::max_steps`]). A voxel which fails changes nothing but its step counts.
    pub status: i32,
    /// The accepted step attempts.
    pub accepted: u64,
    /// The rejected step attempts.
    pub rejected: u64,
    /// The largest move of the projection onto the laws, `|T_j - s_j| / max(T_j, atol sum_{k in
    /// j} |w_k|)`: against the law's total, or against its absolute tolerance where the total is
    /// below it; 0 where no law was projected.
    pub projection: f64,
}

/// The step of the cell `cell` of `model` in the voxel `voxel` from `t0` s to `t1` s, integrated
/// by `integrator` (see the module documentation) with the working arrays `scratch`, in the
/// order of operations the CUDA kernel repeats, `R` the cell model's `REAL`:
///
/// ```text
/// t     = the voxel's tissue fraction (f32 to f64); S_phase = its storage in a field of the
///         phase (the transport's)
/// p     = CellModel::point(shares, t, volume, mapped)              each to REAL
/// atol  = CellModel::integration_atol(shares)                      double
/// per link l:  A_l = S_phase(l) * u_l + register_l (double);  y[state_l] = REAL(A_l / volume)
/// y     = [stored states] with the linked states above
/// T_j   = sum_{k in law j} w_k * x_k, x_k = A_l / volume for a linked state, else y_k
///         (double, k ascending)
/// integrate y from 0 to REAL((t1 - t0) / time_unit_s), the cell's step h, at REAL(atol)
/// species states below 0 -> 0
/// each law j: s_j = sum_{k in j} w_k * y_k (double); if s_j > 0: y_k = REAL(y_k * (T_j / s_j))
///       for k in j but its closing link; the projection the largest |T_j - s_j| / max(T_j, atol
///       sum |w_k|)
/// links that do not close (in link order): A'_l = volume * y[state_l]; write back
///       (single: rint)
/// closing link c of law j: A'_c = volume * (T_j - sum_{k in j, k != c} w_k * y'_k) / w_c
///       (double, k ascending), y'_k of another link the value its written-back amount gives
///       (single: after the rint), else y_k
/// write back: u_l = A'_l <= 0 ? 0 : REAL(A'_l / S_phase(l)); register_l = A'_l - S_phase(l) *
///       u_l (single only)
/// store y_k for k not linked
/// ```
///
/// The closing link of a law is its first link of the blood phase, else its first link
/// ([`crate::cells::CellLaw::closing`]); a link in no law is written back like one that does not
/// close. The projection scales every state of the law but the closing link, so the remainder is
/// `volume T_j y_c / s_j >= 0` up to rounding (in fixed point that of the other links' `rint`). A
/// remainder `A'_c <= 0` (that rounding, where the closing link's state is 0) is read as 0: the
/// field's concentration 0, the exchange booked from the amount as it was (on the CPU the
/// register keeps the remainder in single; on a CUDA device in single the fixed-point amount is
/// `rint(A' scale)` and the exchange the units before less those after). On the CPU the register
/// keeps the amount of a link that does not close exactly, so its `y'_k` is `y_k`; the
/// device's `rint` of the fixed point is the rounding its `y'_k` takes.
///
/// The model is autonomous ([`CellModel::load`] refuses one which reads the time), so each
/// split step runs from the model's time 0 over its length, computed in double: in single the
/// length does not take the rounding of the absolute times, which grows with them.
///
/// A failing integration ([`Coupled::status`] not 0) leaves the fields, the registers, the
/// stored states and the step as they were.
///
/// # Panics
///
/// Where `integrator` or `scratch` is not of `model`'s sizes, `cell.stored` is not of its stored
/// states, or `cell.links` not one per link of `model`.
pub fn couple<R: CellReal>(
    model: &CellModel,
    integrator: &HostIntegrator<R>,
    t0: f64,
    t1: f64,
    voxel: Voxel<'_>,
    cell: CellState<'_, R>,
    scratch: &mut CellScratch<R>,
) -> Coupled {
    assert_eq!(cell.stored.len(), model.stored.len(), "the stored states");
    assert_eq!(scratch.totals.len(), model.laws.len(), "the laws");
    assert_eq!(cell.links.len(), model.links.len(), "a field per link");
    let CellScratch {
        p,
        y,
        totals,
        amounts,
        link_of,
    } = scratch;
    let t = f64::from(voxel.tissue);
    let storage = |l: usize| voxel.storage[phase_index(model.links[l].phase)];
    let point = model.point(voxel.shares, t, voxel.volume, voxel.mapped);
    for (slot, value) in p.iter_mut().zip(point) {
        *slot = R::of(value);
    }
    let atol = model.integration_atol(voxel.shares);
    for (l, (amount, link)) in amounts.iter_mut().zip(&cell.links).enumerate() {
        *amount = storage(l) * (*link.u).into() + *link.register;
    }
    y.fill(R::default());
    for (&k, &value) in model.stored.iter().zip(cell.stored.iter()) {
        y[k] = value;
    }
    // Each linked term of T is its field's amount in double, not y[link]: in single, y[link] is
    // A / volume rounded to `float`, which would move each voxel's total by that rounding every
    // split step (about 6e-8 of the field's amount). In double the two are the same.
    for (link, &amount) in model.links.iter().zip(amounts.iter()) {
        y[link.state] = R::of(amount / voxel.volume);
    }
    for (law, slot) in model.laws.iter().zip(totals.iter_mut()) {
        let mut total = 0.0;
        for &(k, w) in &law.states {
            total += w * match link_of[k] {
                Some(l) => amounts[l] / voxel.volume,
                None => y[k].into(),
            };
        }
        *slot = total;
    }
    let mut h = *cell.h;
    let span = R::of((t1 - t0) / model.time_unit_s);
    let run = integrator.integrate(
        [R::default(), span],
        y,
        p,
        &mut h,
        R::of(model.rtol),
        R::of(atol),
        model.max_steps,
    );
    let mut coupled = Coupled {
        status: run.status,
        accepted: run.accepted,
        rejected: run.rejected,
        projection: 0.0,
    };
    if run.status != 0 {
        return coupled;
    }
    for (value, &species) in y.iter_mut().zip(&model.species) {
        if species && *value < R::default() {
            *value = R::default();
        }
    }
    for (law, &total) in model.laws.iter().zip(totals.iter()) {
        let sum = law_sum(&law.states, y);
        if sum > 0.0 {
            // Every state of the law but its closing link, the links that do not close included:
            // the closing link's remainder is then `T y_c / s >= 0`. Scaling the cell's states
            // alone would leave a link that does not close its share of the clamp's excess where
            // `s > T`, the remainder below 0 where the closing field is drained.
            let ratio = total / sum;
            let closing = law.closing.map(|c| model.links[c].state);
            for &(k, _) in &law.states {
                if Some(k) != closing {
                    y[k] = R::of(y[k].into() * ratio);
                }
            }
            // The projection's move against the larger of the total and the law's floor, its
            // absolute tolerance: atol times the sum of its coefficients' magnitudes.
            let weights: f64 = law.states.iter().map(|&(_, w)| w.abs()).sum();
            let least = atol * weights;
            let moved = (total - sum).abs() / total.max(least);
            coupled.projection = coupled.projection.max(moved);
        }
    }
    let mut links = cell.links;
    // The links that do not close their law (or are in none) take the model's species as it is:
    // not negative, its amount exact.
    for (l, link) in links.iter_mut().enumerate() {
        if !model.closes(l) {
            let after = voxel.volume * y[model.links[l].state].into();
            write_back(after, storage(l), link);
        }
    }
    // The closing link of each law what the law leaves for it.
    for (law, &total) in model.laws.iter().zip(totals.iter()) {
        let Some(c) = law.closing else {
            continue;
        };
        let closing = model.links[c].state;
        let (mut rest, mut w_closing) = (0.0, 0.0);
        for &(k, w) in &law.states {
            if k == closing {
                w_closing = w;
            } else {
                rest += w * y[k].into();
            }
        }
        let after = voxel.volume * (total - rest) / w_closing;
        write_back(after, storage(c), &mut links[c]);
    }
    for (&k, value) in model.stored.iter().zip(cell.stored.iter_mut()) {
        *value = y[k];
    }
    *cell.h = h;
    coupled
}

/// The amount `after` in mM um^3 written back to the field `link` of the storage `storage` um^3:
/// its concentration `after / storage` in `REAL`, 0 where `after <= 0`; in single its register
/// what the concentration leaves out of `after`.
fn write_back<R: CellReal>(after: f64, storage: f64, link: &mut LinkState<'_, R>) {
    *link.u = if after <= 0.0 {
        R::default()
    } else {
        R::of(after / storage)
    };
    if R::PRECISION == Precision::Single {
        *link.register = after - storage * (*link.u).into();
    }
}

/// The place of `phase` in the storages of a voxel ([`Voxel::storage`]): the blood 0, the bile 1.
fn phase_index(phase: Phase) -> usize {
    match phase {
        Phase::Blood => 0,
        Phase::Bile => 1,
    }
}

/// `sum_{k in law} w_k y_k` in double, the states ascending.
fn law_sum<R: CellReal>(law: &[(usize, f64)], y: &[R]) -> f64 {
    let mut sum = 0.0;
    for &(k, w) in law {
        sum += w * y[k].into();
    }
    sum
}
