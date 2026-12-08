//! The coupled step of one voxel's cell model over a split step ([`couple`]), the reference the
//! CUDA kernel repeats operation for operation.
//!
//! The cell model of a voxel holds the voxel's amount of each linked field in the field's phase as
//! the linked species ([`CellModel::links`]), `y[link] = A / volume`: the model's amounts are in
//! units of the voxel's volume, its compartments the voxel's phases in those units
//! ([`CellModel::point`]). Before the step the total `T_j` of every conservation law of the model
//! is taken in double, each linked species' term from its field's amount in double; after the
//! integration each species below 0 goes to 0, each law is projected back onto its total by
//! scaling its states but the linked ones, the bile takes the model's bile species as it is,
//! `A_bile' = volume y[bile]`, and the blood gets what the law of the links leaves for it:
//! `A' = volume (T - sum_{k in law, k != blood} w_k y_k) / w_blood`. So the voxel's total of the
//! law is exact by construction to the rounding of double, and the exchange with the blood is
//! `A - A'`, with the bile `A_bile - A_bile'`. In single precision the cell model's states and
//! the fields' concentrations are `float`s: the register of each field's voxel keeps what the
//! rounding of the concentration leaves out of its amount, and the totals do not see the
//! rounding of `A / volume` to the integrator's input, so a voxel's total closes in single as in
//! double.

use std::fmt;
use std::sync::Arc;

use contracts::Precision;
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
/// use contracts::Precision;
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
pub struct Voxel {
    /// The voxel's tissue fraction.
    pub tissue: f32,
    /// The shares of the tissue's phases: the blood's the field's porosity.
    pub shares: PhaseShares,
    /// The volume of a voxel in um^3.
    pub volume: f64,
    /// The voxel's blood volume in um^3, `shares.blood * tissue * volume`: the storage of its cell
    /// in the transport ([`crate::transport::TransportPlan::storage`]), its one source.
    pub storage: f64,
    /// The voxel's bile volume in um^3, `shares.bile * tissue * volume`: the storage of its cell
    /// in the transport of the bile's field; 0 where the cells have no bile link.
    pub bile_storage: f64,
}

/// What the coupling of a voxel changes of the bile's field: its concentration and register.
#[derive(Debug)]
pub struct LinkState<'a, R> {
    /// The concentration of the voxel's bile in mM.
    pub u: &'a mut R,
    /// The register: in single precision the amount in mM um^3 the rounding of `u` to `REAL`
    /// left out; 0 in double.
    pub register: &'a mut f64,
}

/// What the coupling of a voxel changes: its blood, its bile where the cells have a bile link,
/// and its cell.
#[derive(Debug)]
pub struct CellState<'a, R> {
    /// The concentration of the voxel's blood in mM.
    pub u: &'a mut R,
    /// The register: in single precision the amount in mM um^3 the rounding of `u` to `REAL`
    /// left out; 0 in double.
    pub register: &'a mut f64,
    /// The voxel's bile, where the cells have a bile link ([`CellModel::bile_link`]).
    pub bile: Option<LinkState<'a, R>>,
    /// The stored states of the cell ([`CellModel::stored`]), in the model's units.
    pub stored: &'a mut [R],
    /// The step of the cell in the model's time, 0 for an estimate.
    pub h: &'a mut R,
}

/// The working arrays of [`couple`] for the cells of a model, which a block of cells allocates
/// once: the parameters of a point, its states and the totals of the laws.
#[derive(Debug, Clone)]
pub struct CellScratch<R> {
    /// The parameters of the point.
    p: Vec<R>,
    /// The states of the point.
    y: Vec<R>,
    /// The total of each law, the law of the links first.
    totals: Vec<f64>,
}

impl<R: CellReal> CellScratch<R> {
    /// The working arrays of the cells of `model`.
    pub fn new(model: &CellModel) -> CellScratch<R> {
        CellScratch {
            p: vec![R::default(); model.source.parameter_ids.len()],
            y: vec![R::default(); model.source.state_ids.len()],
            totals: vec![0.0; 1 + model.other_laws.len()],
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
/// t     = the voxel's tissue fraction (f32 to f64); S = its storage (the transport's)
/// p     = CellModel::point(shares, t, volume)                      each to REAL
/// atol  = CellModel::integration_atol(shares)                      double
/// A     = S * u + register                                         double
/// B     = S_bile * u_bile + register_bile (with a bile link)       double
/// y     = [stored states], y[blood] = REAL(A / volume), y[bile] = REAL(B / volume)
/// T_j   = sum_{k in law j} w_k * x_k, x_blood = A / volume, x_bile = B / volume, else y_k
///         (double, k ascending)
/// integrate y from 0 to REAL((t1 - t0) / time_unit_s), the cell's step h, at REAL(atol)
/// species states below 0 -> 0
/// each law j: s_j = sum_{k in j} w_k * y_k (double); if s_j > 0: y_k = REAL(y_k * (T_j / s_j))
///       for k in j but the links; the projection the largest |T_j - s_j| / max(T_j, atol sum
///       |w_k|)
/// B'    = volume * y[bile]                                         double
/// u_bile = B' <= 0 ? 0 : REAL(B' / S_bile); register_bile = B' - S_bile * u_bile (single only)
/// A'    = volume * (T - sum_{k in law, k != blood} w_k * y_k) / w_blood   (double, k ascending)
/// u     = A' <= 0 ? 0 : REAL(A' / S);  register = A' - S * u (single only)
/// store y_k for k not linked
/// ```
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
/// states, or `cell.bile` is given without a bile link of `model` or not given with one.
pub fn couple<R: CellReal>(
    model: &CellModel,
    integrator: &HostIntegrator<R>,
    t0: f64,
    t1: f64,
    voxel: Voxel,
    cell: CellState<'_, R>,
    scratch: &mut CellScratch<R>,
) -> Coupled {
    assert_eq!(cell.stored.len(), model.stored.len(), "the stored states");
    assert_eq!(scratch.totals.len(), 1 + model.other_laws.len(), "the laws");
    let blood_link = model.blood_link().state;
    let bile_link = model.bile_link().map(|l| l.state);
    assert_eq!(
        bile_link.is_some(),
        cell.bile.is_some(),
        "the voxel's bile with a bile link alone"
    );
    let CellScratch { p, y, totals } = scratch;
    let t = f64::from(voxel.tissue);
    let storage = voxel.storage;
    for (slot, value) in p.iter_mut().zip(model.point(voxel.shares, t, voxel.volume)) {
        *slot = R::of(value);
    }
    let atol = model.integration_atol(voxel.shares);
    let amount = storage * (*cell.u).into() + *cell.register;
    let bile_amount =
        (cell.bile.as_ref()).map_or(0.0, |b| voxel.bile_storage * (*b.u).into() + *b.register);
    y.fill(R::default());
    for (&k, &value) in model.stored.iter().zip(cell.stored.iter()) {
        y[k] = value;
    }
    // Each linked term of T is its field's amount in double, not y[link]: in single, y[link] is
    // A / volume rounded to `float`, which would move each voxel's total by that rounding every
    // split step (about 6e-8 of the field's amount). In double the two are the same.
    let linked = amount / voxel.volume;
    let bile_linked = bile_amount / voxel.volume;
    y[blood_link] = R::of(linked);
    if let Some(k) = bile_link {
        y[k] = R::of(bile_linked);
    }
    let laws = || std::iter::once(&model.law).chain(&model.other_laws);
    for (law, slot) in laws().zip(totals.iter_mut()) {
        let mut total = 0.0;
        for &(k, w) in law {
            total += w * if k == blood_link {
                linked
            } else if Some(k) == bile_link {
                bile_linked
            } else {
                y[k].into()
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
    for (law, &total) in laws().zip(totals.iter()) {
        let sum = law_sum(law, y);
        if sum > 0.0 {
            let ratio = total / sum;
            for &(k, _) in law {
                if k != blood_link && Some(k) != bile_link {
                    y[k] = R::of(y[k].into() * ratio);
                }
            }
            // The projection's move against the larger of the total and the law's floor, its
            // absolute tolerance: atol times the sum of its coefficients' magnitudes.
            let weights: f64 = law.iter().map(|&(_, w)| w.abs()).sum();
            let least = atol * weights;
            let moved = (total - sum).abs() / total.max(least);
            coupled.projection = coupled.projection.max(moved);
        }
    }
    if let (Some(k), Some(bile)) = (bile_link, cell.bile) {
        // The bile takes the model's bile species as it is: not negative, its amount exact.
        let after = voxel.volume * y[k].into();
        *bile.u = if after <= 0.0 {
            R::default()
        } else {
            R::of(after / voxel.bile_storage)
        };
        if R::PRECISION == Precision::Single {
            *bile.register = after - voxel.bile_storage * (*bile.u).into();
        }
    }
    let mut rest = 0.0;
    let mut w_link = 0.0;
    for &(k, w) in &model.law {
        if k == blood_link {
            w_link = w;
        } else {
            rest += w * y[k].into();
        }
    }
    let blood = voxel.volume * (totals[0] - rest) / w_link;
    *cell.u = if blood <= 0.0 {
        R::default()
    } else {
        R::of(blood / storage)
    };
    if R::PRECISION == Precision::Single {
        *cell.register = blood - storage * (*cell.u).into();
    }
    for (&k, value) in model.stored.iter().zip(cell.stored.iter_mut()) {
        *value = y[k];
    }
    *cell.h = h;
    coupled
}

/// `sum_{k in law} w_k y_k` in double, the states ascending.
fn law_sum<R: CellReal>(law: &[(usize, f64)], y: &[R]) -> f64 {
    let mut sum = 0.0;
    for &(k, w) in law {
        sum += w * y[k].into();
    }
    sum
}
