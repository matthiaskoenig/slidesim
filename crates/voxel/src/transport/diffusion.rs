//! The implicit diffusion of a transport's step on the CPU: after the upwind sweep has advected
//! the field (`transport::sweep`, the values `u'`), one backward Euler step of the diffusion alone
//! takes the tissue cells to the step's end (`u''`), solved by the preconditioned conjugate
//! gradient. The nodes of the trees do not diffuse.
//!
//! Over the tissue cells `c` of storage `S_c` with the faces `f` of their rows:
//!
//! ```text
//! (S_c / dt) u''_c + sum_f D_f (u''_c - w_f) = (S_c / dt) u'_c
//!   w_f = u''_nb across a tissue face; the inflow concentration at t + dt across an inflow held
//!   link (an arterial or portal bead link); no term across an outflow held link (a venous bead
//!   link), nor across a root
//! ```
//!
//! with the diffusive conductances `D_f` of the plan ([`TransportPlan`]). The matrix is
//! symmetric, and with its two-point fluxes an M-matrix: the step keeps every value at least 0
//! and, without sources, within the range of the values and inflows at any step.
//!
//! The solve runs on the voxels of the grid, a voxel that is no tissue cell no unknown, every
//! vector a value per voxel: the conjugate gradient from `u'` with its dot products the sums of
//! [`crate::reduce`] in their brick shape (those of one pass together, [`grid_sums`]),
//! preconditioned by one V-cycle of the tissue multigrid of the system ([`Multigrid::of_operator`])
//! where the step couples the cells, `kappa = dt max_c sum_f D_f / S_c` above [`KAPPA_VCYCLE`],
//! else by the diagonal (Jacobi): the vessel sets' fields (kappa 0.088 or less at the shipped step)
//! converge in a few iterations of it and pay no V-cycle. The diagonal is the operator's
//! ([`crate::multigrid::Operator::diagonal`]); a row `(A x)_c = diag_c x_c - sum_f D_f x_nb` sums
//! its neighbours in the order `-x, +x, -y, +y, -z, +z`. The solve stops at `||r|| <= rtol ||b||`
//! (rtol at least [`DIFFUSION_RESIDUAL_FLOOR`] `eps (1 + 2 kappa)`) of the true residual `r = b - A
//! x` in double ([`DIFFUSION_RTOL_DOUBLE`]; single precision below), after at most
//! [`DIFFUSION_MAX_ITERATIONS`] iterations ([`VoxelError::Diffusion`]).
//!
//! The solution is applied in flux form: each face moves `F_f = dt D_f (u''_c - w_f)` out of its
//! cell, the cell's amount `S_c u'_c - sum_f F_f` over its row in its order (the tissue faces
//! towards -z, -y, -x, +x, +y, +z, then its held links), its value that amount over its storage
//! (0 where the solve's tolerance leaves it below 0). A tissue face's flux is taken from one cell
//! and given to the other, its bits negated, so the amount changes only through the held links:
//! a held link's `-F_f` is booked as its boundary's inflow where it is at least 0, as its outflow
//! (`F_f`) where it is below, each boundary's links summed in the order of their keys
//! (`TransportPlan::boundary_order`).
//!
//! In single precision the solve runs in float as a device runs it, so that the CPU's copy of the
//! single path (the emulated sweep, [`crate::partition::emulate`]) is a device's bits: the faces'
//! and the held links' conductances and the storages over the step rounded to float from double,
//! the diagonal a float sum of them in its order ([`crate::multigrid::Operator::diagonal`]'s), each
//! coarser level of the multigrid built in double from the one before as float holds it and rounded
//! to float once (`Multigrid::of_finest`), the vectors, the operator, the V-cycle and Jacobi in
//! float operation for operation; the dot products of two floats in double, each product exact,
//! summed in the brick shape of [`crate::reduce`]; `alpha` and `beta` in double, rounded to float
//! where they scale a vector. The true residual of float values cannot fall far below `eps_f (1 + 2
//! kappa)` of `||b||` (1e-4 at kappa 1680), so single precision stops on the recurrence's residual,
//! which keeps falling, at [`DIFFUSION_RTOL_SINGLE`], without the true residual's check: the same
//! iterations on any device that repeats the operations. Each face's flux is then rounded once to
//! the field's fixed point (`transport::gpu::fixed_scale`, a unit `2^-e` mM um^3), `rint(k x)` of
//! its float term `x = D_f (u''_c - w_f)` and `k = dt 2^e` as a device's sweep rounds its amounts
//! (R2): the amounts given and taken are integers, so the balance stays exact in fixed point, and a
//! cell's value moves by the units it gave and took over its storage in float. Its value is not its
//! amount over its storage: the sweep keeps a cell's remainder, its amount less its value times its
//! storage, from one step to the next (`new_value_fixed`), up to 1e-5 of the value at a front; a
//! value set from the amount lost that lag, and set 10 trees at 400 um drifted 1.7e-5 from double's
//! over 20 s, against 8.3e-7 with the value moved.
//!
//! Every sum and every cell's operations run in a fixed order and every vector operation per
//! voxel, so the results are the same bit for bit on any number of threads.

use contracts::{Coefficient, ContractError, FieldSpec, Precision};
use rayon::prelude::*;

use super::plan::{FaceKind, NONE, TransportPlan};
use super::{BoundaryTotals, gpu};
use crate::VoxelError;
use crate::cuda::memory::Diffusing;
use crate::multigrid::{Multigrid, OperatorView, Real, diagonal_of, open_faces};

/// The single precision's float.
type R32 = f32;
use crate::partition::emulate::units;
use crate::perfusion::BLOCK;
use crate::reduce::{Accumulator, Neumaier, grid_sums};

/// The tolerance of the diffusion's solve in double precision: `||r|| <= rtol ||b||`.
pub const DIFFUSION_RTOL_DOUBLE: f64 = 1e-12;

/// The factor `c` of the floor of the tolerance in double, `c eps (1 + 2 kappa)` relative to
/// `||b||`: the true residual of the solution in double cannot fall far below `eps ||A|| ||x||`,
/// which is about `eps (1 + 2 kappa) ||b||`, and the residual computed of a row of seven terms
/// carries a few such roundings, so the tolerance rises to eight times that bound where it lies
/// above [`DIFFUSION_RTOL_DOUBLE`]: at a diffusion number above about 280 (the lobule's 1680 stops
/// at 6e-12, a kappa of 1e6 at 3.6e-9), where a floor at the bound itself left the solve within a
/// rounding of never meeting it.
pub const DIFFUSION_RESIDUAL_FLOOR: f64 = 8.0;

/// The tolerance of the diffusion's solve in single precision.
pub const DIFFUSION_RTOL_SINGLE: f64 = 1e-6;

/// The most iterations of the diffusion's conjugate gradient in a step.
pub const DIFFUSION_MAX_ITERATIONS: u32 = 200;

/// The diffusion number `kappa = dt max_c sum_f D_f / S_c` above which the solve is
/// preconditioned by a V-cycle of the tissue multigrid, at or below which by Jacobi, on the CPU
/// and the device alike (the two take the same operations for the same bits), ruling L6-c. Per
/// step on an RTX 4090 of hu-gpu with the device's passes in the order of the voxels
/// (`measure_the_device_preconditioners_cost_by_kappa`, 2026-12-11), set 10 trees at 200 um after
/// 20 s of the bolus in single, ms per step (mean iterations):
///
/// | kappa | Jacobi       | V-cycle     | ratio |
/// |------:|-------------:|------------:|------:|
/// | 0.022 | 24.14 (1.0)  | 27.80 (1.0) |  1.15 |
/// | 0.088 | 26.03 (2.0)  | 27.78 (1.0) |  1.07 |
/// | 0.35  | 27.54 (2.8)  | 27.74 (1.0) |  1.01 |
/// | 1.41  | 34.23 (6.2)  | 33.70 (2.0) |  0.98 |
/// | 5.63  | 50.36 (14.4) | 39.62 (2.9) |  0.79 |
/// | 22.5  | 83.72 (31.4) | 45.60 (3.9) |  0.54 |
///
/// The device is indifferent between the two from 0.35 to 1.4 (a ratio within 2 % of 1, inside the
/// noise of a shared card); on the CPU the crossover lies at 1 to 2, near 1 in double and near 2 in
/// single (`measure_the_preconditioners_cost_by_kappa`, 2026-12-10, 4 threads, set 10 trees at 400
/// um: at 0.57 Jacobi took 544 ms a step against the V-cycle's 571 in double, 229 against 232 in
/// single; at 1.14 745 against 610 in double, 283 against 322 in single). The constant sits at 1
/// for both: within 2 % of the cheaper on the device, and it keeps set 1000 at 100 um on Jacobi up
/// to a step of about 2.8 s (the early check counts the V-cycle from twice a full voxel's kappa,
/// [`diffusing_of`]), where the V-cycle's 7.4 bytes per voxel would take the run past the device's
/// 64 bytes per voxel. A pulse of 1 mM at the SPT's 700 um^2/s, whose field holds the grid's
/// highest frequencies, favours the V-cycle earlier (the same measure, 2026-12-11): in a block of
/// 64^3 voxels of 5 um it takes 0.46 to 0.53 of Jacobi's time from 0.084 to 1.7 in single and 0.36
/// to 0.38 in double; one voxel thick (512 x 512 x 1) the two cost about alike in single up to 1.1
/// (a ratio of 1.0 to 1.45 on steps of under 1 ms) and the V-cycle less from 5.6 on, in double from
/// 0.22 on (0.99 at 0.056, 0.79 at 0.22). The vessel sets' fields at the shipped step (0.088 for
/// set 1000 at 100 um, 0.022 for set 10 at 200 um, kappa scaling with `dt / h^2`) are smooth on the
/// grid's scale and take Jacobi in one iteration or two, and the lobule's 1680 the V-cycle (Jacobi
/// does not converge within [`DIFFUSION_MAX_ITERATIONS`]).
pub const KAPPA_VCYCLE: f64 = 1.0;

/// The preconditioner of a diffusion's conjugate gradient ([`KAPPA_VCYCLE`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preconditioner {
    /// The diagonal of the system.
    Jacobi,
    /// One V-cycle of the tissue multigrid of the system from zero.
    VCycle,
}

/// What a step's solve took ([`Diffusion::step`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiffusionStats {
    /// The iterations of the conjugate gradient (0 where its start met the tolerance).
    pub iterations: u32,
    /// The conjugate gradient's restarts from its true residual, in double where the recurrence's
    /// residual met the tolerance and the true one did not (0 in single, which stops on the
    /// recurrence's).
    pub restarts: u32,
    /// The true residual of the solution relative to the right-hand side, `||b - A x|| / ||b||`
    /// (its absolute value where `b` is 0).
    pub residual: f64,
    /// The preconditioner.
    pub preconditioner: Preconditioner,
    /// The tissue cells whose value the solve's tolerance left below 0, set to 0.
    pub floored: u64,
    /// The amount in mM um^3 the floor added, `sum S_c |u_c|` over those cells, at most `2 dt
    /// ||r|| / S_min` per cell of the solve's residual `r` (0 in single precision, whose amounts
    /// keep their units and whose floor is of the values alone).
    pub floored_amount: f64,
}

/// An inflow held link: a tissue cell's face to an arterial or portal bead, diffusing towards
/// its boundary's inflow concentration.
#[derive(Debug, Clone, Copy)]
struct HeldLink {
    /// The voxel of its tissue cell.
    voxel: usize,
    /// The boundary, by its index in [`TransportPlan::boundaries`].
    boundary: u32,
    /// The diffusive conductance in um^3/s.
    d: f64,
    /// The boundary face of the link, by its index in [`TransportPlan::boundary_faces`].
    face: u32,
}

/// The fixed point of single precision.
#[derive(Debug, Clone, Copy)]
struct Fixed {
    /// The exponent: a unit is `2^-e` mM um^3.
    e: i32,
    /// `2^e`.
    two_e: f32,
    /// `2^-e`.
    inv_two_e: f32,
    /// A tissue cell's storage per tissue fraction, `porosity volume` in float, as a device's
    /// sweep holds it (`emulate/fixed.rs`).
    sv: f32,
}

/// The conjugate gradient of a diffusion in the precision `R`: the operator's coefficients in
/// it, the preconditioner and the vectors, each a value per voxel.
#[derive(Debug)]
struct Solver<R: Real> {
    /// The conductance between each voxel and its neighbour along `+d`, 0 where either is no
    /// tissue cell.
    face: [Vec<R>; 3],
    /// The diagonal of each voxel ([`crate::multigrid::Operator::diagonal`], rounded to `R`).
    diag: Vec<R>,
    /// The storage over the step of each voxel, `S / dt`, rounded to `R`.
    volume: Vec<R>,
    /// The multigrid where the V-cycle preconditions, `None` for Jacobi.
    multigrid: Option<Box<Multigrid<R>>>,
    /// The iterate.
    x: Vec<R>,
    /// The right-hand side.
    b: Vec<R>,
    /// The residual.
    r: Vec<R>,
    /// The preconditioned residual.
    z: Vec<R>,
    /// The direction.
    p: Vec<R>,
    /// The operator times the direction.
    q: Vec<R>,
}

/// The solver in the diffusion's precision.
#[derive(Debug)]
enum Precise {
    /// Double precision.
    Double(Solver<f64>),
    /// Single precision, with the fixed point of its amounts.
    Single(Solver<f32>, Fixed),
}

/// The diffusion number `dt sum_f D_f / S` of a full tissue voxel inside a grid of `dims` voxels
/// of edge `h` um, for the diffusion coefficient `d` um^2/s at the step `dt` s: `dt 2 a d / h^2`
/// with the `a` axes of more than one voxel (the porosity cancels). A field's diffusion number
/// ([`Diffusion::kappa`]) is at least this where the grid has such a voxel (a partial voxel's is
/// up to twice it): what a run knows of its fields' preconditioners before it builds anything
/// ([`crate::host::HostRun::vcycle`]).
pub fn full_voxel_kappa(d: f64, h: f64, dims: [usize; 3], dt: f64) -> f64 {
    let axes = dims.iter().filter(|&&n| n > 1).count() as f64;
    dt * 2.0 * axes * d / (h * h)
}

/// What the implicit diffusion of `field` holds at the step `dt` s on a grid of `dims` voxels of
/// edge `h` um, as a run counts it before it builds anything: nothing where its diffusion
/// coefficient is 0; the V-cycle's levels where its diffusion number may take them, twice a full
/// voxel's ([`full_voxel_kappa`], a partial voxel's being up to twice it) above
/// [`KAPPA_VCYCLE`]; else Jacobi's arrays alone. A coefficient that is a table over a map counts
/// at its table's largest output (`contracts::voxel_field` refuses one today), so the count never
/// falls below what the run holds.
pub fn diffusing_of(field: &FieldSpec, h: f64, dims: [usize; 3], dt: f64) -> Diffusing {
    let d = match &field.diffusion {
        Coefficient::Constant(d) => *d,
        Coefficient::Table(table) => (table.points.iter())
            .map(|&[_, output]| output)
            .fold(0.0, f64::max),
    };
    if d.is_nan() || d <= 0.0 {
        Diffusing::No
    } else if 2.0 * full_voxel_kappa(d, h, dims, dt) > KAPPA_VCYCLE {
        Diffusing::VCycle
    } else {
        Diffusing::Jacobi
    }
}

/// The implicit diffusion of the steps of a transport's field on the CPU ([`Diffusion::new`]),
/// at its step.
#[derive(Debug)]
pub struct Diffusion {
    /// The id of the field.
    field: String,
    /// The voxels of the grid along x, y and z.
    dims: [usize; 3],
    /// The step in s.
    dt: f64,
    /// The tolerance of the solve.
    rtol: f64,
    /// The diffusion number `dt max_c sum_f D_f / S_c`.
    kappa: f64,
    /// The tissue cell of each voxel, [`NONE`] where it is none.
    cell: Vec<u32>,
    /// The voxel of each tissue cell.
    voxel_of: Vec<u32>,
    /// Whether each voxel is a tissue cell, an unknown.
    unknown: Vec<bool>,
    /// The storage of each voxel's tissue cell in um^3, 0 where it is none.
    storage: Vec<f64>,
    /// The least storage of a tissue cell in um^3.
    storage_min: f64,
    /// The sum of the conductances of each voxel's inflow held links in the order of its row, 0
    /// where it has none: the operator's held part.
    held: Vec<f64>,
    /// The held part of each voxel's diagonal in single precision, the float sum of its inflow
    /// held links' conductances in float in the order of its row (empty in double).
    held_single: Vec<f32>,
    /// The greatest `sum_f D_f / S_c` over the cells in 1/s: the diffusion number per s.
    rate: f64,
    /// The preconditioner given in place of the diffusion number's choice (the measures of
    /// [`crate::testing::diffusion_with`]).
    forced: Option<Preconditioner>,
    /// Whether the solve in double restarts once a step at its first convergence, for the tests
    /// of the restart ([`crate::testing::restart_the_diffusion_once_a_step`]).
    restart_once: bool,
    /// The inflow held links of the tissue cells, in the order of the cells and then of their
    /// rows: the order of their keys.
    links: Vec<HeldLink>,
    /// Where each tissue cell's held links start in `links`, and their end.
    link_offsets: Vec<u32>,
    /// The tissue fraction of each voxel, for the storages of single precision (empty in double).
    tissue: Vec<f32>,
    /// The solver.
    precise: Precise,
}

/// The neighbours of a voxel in the order of a transport cell's row, `-z, -y, -x, +x, +y, +z`:
/// the axis and whether it lies above.
const ROW: [(usize, bool); 6] = [
    (2, false),
    (1, false),
    (0, false),
    (0, true),
    (1, true),
    (2, true),
];

/// Errors: [`VoxelError::Contract`] with `message`.
fn invalid(message: String) -> VoxelError {
    VoxelError::Contract(ContractError::Invalid(message))
}

impl Diffusion {
    /// The implicit diffusion of the field of `plan` at the step `dt` s in `precision`: its
    /// operator from the plan's diffusive conductances (its tissue faces' and its arterial and
    /// portal bead links') and storages, its diffusion number and its preconditioner
    /// ([`KAPPA_VCYCLE`]); in single precision the operator rounded to float and the fixed point
    /// of a device's sweep of the plan (`transport::gpu::fixed_scale`). `None` for a field that
    /// does not diffuse (no face of a diffusive conductance above 0): no solve, the sweep's
    /// values are the step's. Built on the threads of the rayon pool it is called in.
    ///
    /// Errors: [`VoxelError::Contract`] for a step that is not finite and positive and, in single
    /// precision, a plan whose fixed point is refused.
    pub fn new(
        plan: &TransportPlan,
        dt: f64,
        precision: Precision,
    ) -> Result<Option<Diffusion>, VoxelError> {
        Diffusion::build(plan, dt, precision, None)
    }

    /// [`Diffusion::new`], its preconditioner `preconditioner` where given (for the measures of
    /// the preconditioners' costs, [`crate::testing::diffusion_with`]).
    ///
    /// Errors: those of [`Diffusion::new`].
    pub(crate) fn build(
        plan: &TransportPlan,
        dt: f64,
        precision: Precision,
        preconditioner: Option<Preconditioner>,
    ) -> Result<Option<Diffusion>, VoxelError> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(invalid(format!(
                "the diffusion step of field '{}' must be finite and > 0, got {dt} s",
                plan.field
            )));
        }
        let tissue_faces = &plan.faces[..plan.tissue_faces];
        let diffuses = tissue_faces.par_iter().any(|f| f.diffusive > 0.0)
            || plan.boundary_faces.iter().any(|f| f.diffusive > 0.0);
        if !diffuses {
            return Ok(None);
        }
        let dims = plan.dims;
        let n = plan.voxel_cell.len();
        let cell = plan.voxel_cell.clone();
        let mut voxel_of = vec![0u32; plan.tissue_cells];
        for (v, &c) in cell.iter().enumerate() {
            if c != NONE {
                voxel_of[c as usize] = v as u32;
            }
        }
        // The tissue faces' conductances, each at its voxel below along its axis.
        let mut face: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; n]);
        for f in tissue_faces {
            let d = match f.kind {
                FaceKind::TissueX => 0,
                FaceKind::TissueY => 1,
                FaceKind::TissueZ => 2,
                FaceKind::Edge => unreachable!("the tissue faces come first"),
            };
            let below = voxel_of[f.up as usize].min(voxel_of[f.down as usize]) as usize;
            face[d][below] = f.diffusive;
        }
        // The inflow held links of each tissue cell in the order of its row, and their sums.
        let n_faces = plan.faces.len();
        let mut links = Vec::new();
        let mut link_offsets = Vec::with_capacity(plan.tissue_cells + 1);
        let mut held = vec![0.0; n];
        for (c, &v) in voxel_of.iter().enumerate() {
            let v = v as usize;
            link_offsets.push(links.len() as u32);
            let (_, bounds) = plan.row(c);
            for &f in bounds {
                let face = &plan.boundary_faces[f as usize - n_faces];
                if face.diffusive > 0.0 {
                    held[v] += face.diffusive;
                    links.push(HeldLink {
                        voxel: v,
                        boundary: face.boundary,
                        d: face.diffusive,
                        face: f - n_faces as u32,
                    });
                }
            }
        }
        link_offsets.push(links.len() as u32);
        let storage: Vec<f64> = (cell.par_iter())
            .map(|&c| {
                if c == NONE {
                    0.0
                } else {
                    plan.storage[c as usize]
                }
            })
            .collect();
        let storage_min = (storage.par_iter().copied())
            .filter(|&s| s > 0.0)
            .reduce(|| f64::INFINITY, f64::min);
        let unknown: Vec<bool> = cell.par_iter().map(|&c| c != NONE).collect();
        // The diffusion number per s: sum_f D_f / S_c over the cells, from the sums alone.
        let view = OperatorView {
            dims,
            face: &face,
            held: &held,
            volume: &[],
            unknown: &unknown,
        };
        let rate = (0..n)
            .into_par_iter()
            .filter(|&v| unknown[v])
            .map(|v| diffusive_sum(&view, v) / storage[v])
            .reduce(|| 0.0, f64::max);
        let (precise, rtol, tissue) = match precision {
            Precision::Double => (
                Precise::Double(Solver::new(face, n)),
                DIFFUSION_RTOL_DOUBLE,
                Vec::new(),
            ),
            Precision::Single => {
                let e = gpu::fixed_scale(&gpu::FixedBounds::of_plan(plan))?;
                let fixed = Fixed {
                    e,
                    two_e: 2f32.powi(e),
                    inv_two_e: 2f32.powi(-e),
                    sv: (plan.porosity * plan.grid.voxel_volume_um3()) as f32,
                };
                let tissue = (0..n)
                    .into_par_iter()
                    .map(|v| plan.fractions.tissue(v))
                    .collect();
                let single = face.map(R32::of_vec);
                (
                    Precise::Single(Solver::new(single, n), fixed),
                    DIFFUSION_RTOL_SINGLE,
                    tissue,
                )
            }
        };
        // In single precision the held part of the diagonal is a float sum of the held links'
        // conductances in float, as a device sums them.
        let held_single = match precision {
            Precision::Double => Vec::new(),
            Precision::Single => {
                let mut held = vec![0.0f32; n];
                for (c, &v) in voxel_of.iter().enumerate() {
                    let from = link_offsets[c] as usize..link_offsets[c + 1] as usize;
                    for link in &links[from] {
                        held[v as usize] += link.d as R32;
                    }
                }
                held
            }
        };
        let mut diffusion = Diffusion {
            field: plan.field.clone(),
            dims,
            dt: f64::NAN,
            rtol,
            kappa: f64::NAN,
            cell,
            voxel_of,
            unknown,
            storage,
            storage_min,
            held,
            held_single,
            rate,
            forced: preconditioner,
            restart_once: false,
            links,
            link_offsets,
            tissue,
            precise,
        };
        diffusion.set_step(dt);
        Ok(Some(diffusion))
    }

    /// Takes the diffusion to the step `h` s: the storages over the step, the diagonal, the
    /// diffusion number and the preconditioner it chooses ([`KAPPA_VCYCLE`]) with the multigrid
    /// built anew where it is the V-cycle, in place of those of the step before; the faces, the
    /// held links and the vectors of the conjugate gradient stay, so a rest of the steps (a step
    /// shortened to a stop) holds no second set of them. Nothing where `h` is the step already.
    /// Runs on the threads of the rayon pool it is called in.
    pub(crate) fn set_step(&mut self, h: f64) {
        if h.to_bits() == self.dt.to_bits() {
            return;
        }
        let kappa = h * self.rate;
        // The step before's coefficients go first: the step's own are built in their place, so
        // the two sets never stand side by side.
        match &mut self.precise {
            Precise::Double(solver) => solver.clear(),
            Precise::Single(solver, _) => solver.clear(),
        }
        let vcycle = match self.forced {
            Some(p) => p == Preconditioner::VCycle,
            None => kappa > KAPPA_VCYCLE,
        };
        let volume: Vec<f64> = self.storage.par_iter().map(|&s| s / h).collect();
        let (dims, unknown) = (self.dims, &self.unknown[..]);
        match &mut self.precise {
            Precise::Double(solver) => {
                let view = OperatorView {
                    dims,
                    face: &solver.face,
                    held: &self.held,
                    volume: &volume,
                    unknown,
                };
                let diag = view.diagonal();
                let multigrid = vcycle.then(|| Multigrid::of_view(view));
                solver.set(diag, volume, multigrid);
            }
            Precise::Single(solver, _) => {
                // Every coefficient in float as a device holds it: the storages over the step
                // rounded from double, the diagonal a float sum of the float terms, each level of
                // the multigrid from the one before in float.
                let volume = R32::of_vec(volume);
                let held = &self.held_single;
                let diag = diagonal_of(dims, &solver.face, held, &volume, unknown);
                let multigrid = vcycle.then(|| {
                    let face = open_faces(dims, &solver.face, unknown);
                    Multigrid::of_finest(dims, face, diag.clone(), held.clone(), volume.clone())
                });
                solver.set(diag, volume, multigrid);
            }
        }
        (self.dt, self.kappa) = (h, kappa);
    }

    /// The step in s.
    pub fn dt(&self) -> f64 {
        self.dt
    }

    /// The diffusion number of the step, `kappa = dt max_c sum_f D_f / S_c` over the tissue
    /// cells with the conductances of their faces and their inflow held links: how far a step
    /// spreads a cell into its neighbours, which decides the preconditioner ([`KAPPA_VCYCLE`]).
    pub fn kappa(&self) -> f64 {
        self.kappa
    }

    /// The preconditioner of the solve.
    pub fn preconditioner(&self) -> Preconditioner {
        let vcycle = match &self.precise {
            Precise::Double(solver) => solver.multigrid.is_some(),
            Precise::Single(solver, _) => solver.multigrid.is_some(),
        };
        if vcycle {
            Preconditioner::VCycle
        } else {
            Preconditioner::Jacobi
        }
    }

    /// One step from the values `u` after the sweep (`u'`, the cells' values in the order of
    /// [`super::Transport::state`], the tissue cells first) to the step's end, written to `u`;
    /// `inflow_at_end` the inflow concentration of each boundary at the step's end; the amounts
    /// of the held links added to `totals`' inflow and outflow of their boundaries. In single
    /// precision each cell's amount is its fixed point's of its value, `rint(2^e S u)`
    /// (`Diffusion::step_fixed`). Runs on the threads of the rayon pool it is called in.
    ///
    /// Errors: [`VoxelError::Diffusion`] where the solve does not reach its tolerance (`u` then
    /// holds the values after the sweep).
    ///
    /// # Panics
    ///
    /// Where `inflow_at_end` or `totals` do not have a value per boundary of the plan, or `u`
    /// has fewer values than the tissue cells.
    pub fn step(
        &mut self,
        u: &mut [f64],
        inflow_at_end: &[f64],
        totals: &mut BoundaryTotals,
    ) -> Result<DiffusionStats, VoxelError> {
        let (stats, entering) = self.step_links(u, inflow_at_end)?;
        self.book(totals, &entering);
        Ok(stats)
    }

    /// [`Diffusion::step`], nothing booked: what its solve took and the amount that entered
    /// through each held link (in the order of the links' keys), below 0 where it left.
    ///
    /// Errors: those of [`Diffusion::step`].
    fn step_links(&mut self, u: &mut [f64], inflow_at_end: &[f64]) -> Result<Solved, VoxelError> {
        let fixed = match &self.precise {
            Precise::Double(_) => None,
            Precise::Single(_, fixed) => Some(*fixed),
        };
        match fixed {
            None => {
                let (stats, r_norm) = self.solve(u, inflow_at_end)?;
                let (floored, floored_amount, entering) =
                    self.apply_double(u, inflow_at_end, r_norm);
                let stats = DiffusionStats {
                    floored,
                    floored_amount,
                    ..stats
                };
                Ok((stats, entering))
            }
            Some(fixed) => {
                let mut amounts: Vec<i64> = (self.voxel_of.par_iter().enumerate())
                    .map(|(c, &v)| {
                        let storage = fixed.sv * self.tissue[v as usize];
                        units(storage * u[c] as f32, fixed.two_e)
                    })
                    .collect();
                self.step_fixed(u, &mut amounts, inflow_at_end)
            }
        }
    }

    /// [`Diffusion::step`] in single precision on the fixed-point amounts `amounts` of the tissue
    /// cells (a unit `2^-e` mM um^3), which the step's fluxes change in integers: the amounts of
    /// the emulated sweep of a device ([`crate::partition::emulate`]). Each value moves by the
    /// units its cell gave and took over its storage in float. Nothing is booked: returns what its
    /// solve took and the amount that entered through each held link (`Diffusion::step_links`).
    ///
    /// Errors: those of [`Diffusion::step`].
    ///
    /// # Panics
    ///
    /// Those of [`Diffusion::step`], in double precision, and where `amounts` has fewer values
    /// than the tissue cells.
    pub(crate) fn step_fixed(
        &mut self,
        u: &mut [f64],
        amounts: &mut [i64],
        inflow_at_end: &[f64],
    ) -> Result<Solved, VoxelError> {
        let (stats, _) = self.solve(u, inflow_at_end)?;
        let (floored, entering) = self.apply_fixed(u, amounts, inflow_at_end);
        Ok((DiffusionStats { floored, ..stats }, entering))
    }

    /// Sets each tissue cell's `values[c]` to `f(c, v, values[c])` of the cell `c` and its voxel
    /// `v`, on the threads of the rayon pool.
    fn each_cell<T: Send>(&self, values: &mut [T], f: impl Fn(usize, usize, &mut T) + Sync) {
        let tissue = self.voxel_of.len();
        (values[..tissue].par_chunks_mut(BLOCK).enumerate()).for_each(|(k, values)| {
            for (i, value) in values.iter_mut().enumerate() {
                let c = k * BLOCK + i;
                f(c, self.voxel_of[c] as usize, value);
            }
        });
    }

    /// Solves the step's system from the values `u` after the sweep in the diffusion's
    /// precision, the solution in its solver's `x`.
    ///
    /// Errors: [`VoxelError::Diffusion`] where it does not reach its tolerance.
    fn solve(
        &mut self,
        u: &[f64],
        inflow_at_end: &[f64],
    ) -> Result<(DiffusionStats, f64), VoxelError> {
        let preconditioner = self.preconditioner();
        let grid = Grid {
            dims: self.dims,
            cell: &self.cell,
            unknown: &self.unknown,
            links: &self.links,
            link_offsets: &self.link_offsets,
        };
        let (solved, [iterations, restarts], residual, r_norm) = match &mut self.precise {
            Precise::Double(solver) => {
                let floor = DIFFUSION_RESIDUAL_FLOOR * f64::EPSILON * (1.0 + 2.0 * self.kappa);
                let rtol = self.rtol.max(floor);
                solver.solve(&grid, u, inflow_at_end, rtol, true, self.restart_once)
            }
            Precise::Single(solver, _) => {
                solver.solve(&grid, u, inflow_at_end, self.rtol, false, false)
            }
        };
        if !solved {
            return Err(VoxelError::Diffusion {
                field: self.field.clone(),
                time: f64::NAN,
                kappa: self.kappa,
                iterations,
                residual,
            });
        }
        let stats = DiffusionStats {
            iterations,
            restarts,
            residual,
            preconditioner,
            floored: 0,
            floored_amount: 0.0,
        };
        Ok((stats, r_norm))
    }

    /// Calls `each(d, nb)` with each tissue face of the voxel `v` of a conductance above 0 in
    /// `face` and its neighbour, in the order of its row.
    fn faces_of<R: Real>(&self, face: &[Vec<R>; 3], v: usize, mut each: impl FnMut(R, usize)) {
        let [nx, ny, _] = self.dims;
        let stride = [1, nx, nx * ny];
        let ijk = [v % nx, v / nx % ny, v / (nx * ny)];
        for (d, above) in ROW {
            if above {
                if ijk[d] + 1 < self.dims[d] {
                    let g = face[d][v];
                    if g > R::ZERO {
                        each(g, v + stride[d]);
                    }
                }
            } else if ijk[d] > 0 {
                let g = face[d][v - stride[d]];
                if g > R::ZERO {
                    each(g, v - stride[d]);
                }
            }
        }
    }

    /// Applies the solution in double: each cell's amount `S_c u'_c` less its faces' and its
    /// held links' fluxes `dt (D_f (u''_c - w_f))` in the order of its row, its value that amount
    /// over its storage; the held links' amounts booked into `totals`. That value is `x_c + dt r_c
    /// / S_c` of the solution `x` and its residual `r`, and `x` lies within `dt ||r|| / S_min` of
    /// the exact solution, which is at least 0: a value below 0 by at most `2 dt ||r|| / S_min`
    /// (and the rounding of its amount) is set to 0, a value further below is a broken solve
    /// (debug builds assert it). Returns the cells floored, the amount the floor added and the
    /// amount that entered through each held link.
    fn apply_double(
        &self,
        u: &mut [f64],
        inflow_at_end: &[f64],
        r_norm: f64,
    ) -> (u64, f64, Vec<f64>) {
        let Precise::Double(solver) = &self.precise else {
            unreachable!("the solve in double");
        };
        let (x, dt) = (&solver.x, self.dt);
        let w = |link: &HeldLink| inflow_at_end[link.boundary as usize];
        let below = 2.0 * dt * r_norm / self.storage_min;
        self.each_cell(u, |c, v, u| {
            let mut amount = self.storage[v] * *u;
            let mut moved = amount.abs();
            self.faces_of(&solver.face, v, |d, nb| {
                let flux = dt * (d * (x[v] - x[nb]));
                moved += flux.abs();
                amount -= flux;
            });
            for link in self.links_of(c) {
                let flux = dt * (link.d * (x[v] - w(link)));
                moved += flux.abs();
                amount -= flux;
            }
            let value = amount / self.storage[v];
            debug_assert!(
                value >= -(below + 8.0 * f64::EPSILON * moved / self.storage[v]),
                "the diffusion's value {value} of cell {c} below 0 beyond its solve's tolerance \
                 ({below:e})"
            );
            *u = value;
        });
        // The floor per block of the cells, its amount summed in the order of the cells, then the
        // blocks' in their order: the same bits on any number of threads.
        let blocks: Vec<(u64, f64)> = (u[..self.voxel_of.len()].par_chunks_mut(BLOCK).enumerate())
            .map(|(k, values)| {
                let mut block = (0, 0.0);
                for (i, u) in values.iter_mut().enumerate().filter(|(_, u)| **u < 0.0) {
                    block.0 += 1;
                    block.1 += -*u * self.storage[self.voxel_of[k * BLOCK + i] as usize];
                    *u = 0.0;
                }
                block
            })
            .collect();
        let (floored, floored_amount) =
            (blocks.iter()).fold((0, 0.0), |sum, block| (sum.0 + block.0, sum.1 + block.1));
        let entering = (self.links.iter())
            .map(|link| -(dt * (link.d * (x[link.voxel] - w(link)))))
            .collect();
        (floored, floored_amount, entering)
    }

    /// Applies the solution in single precision: each face's flux in units of the fixed point,
    /// `rint(k D (u''_c - w_f))` in float with `k = dt 2^e` and the conductances in float, taken
    /// from each cell's amount in the order of its row; its value moved by the units it moved over
    /// its storage in float, `u' + (m 2^-e) / S` (0 below 0, the amount kept: the balance stays
    /// exact), so that the amount's remainder over its value, which the sweep carries from step to
    /// step, stays the sweep's. Returns the cells floored and the amount that entered through
    /// each held link, its units'.
    fn apply_fixed(
        &self,
        u: &mut [f64],
        amounts: &mut [i64],
        inflow_at_end: &[f64],
    ) -> (u64, Vec<f64>) {
        let Precise::Single(solver, fixed) = &self.precise else {
            unreachable!("a step in fixed point is one of single precision");
        };
        let k = self.dt as f32 * fixed.two_e;
        let x = &solver.x;
        let w = |link: &HeldLink| inflow_at_end[link.boundary as usize] as f32;
        let flux = |d: f32, a: f32, b: f32| units(d * (a - b), k);
        let tissue = self.voxel_of.len();
        let values = u[..tissue].par_chunks_mut(BLOCK);
        (values
            .zip(amounts[..tissue].par_chunks_mut(BLOCK))
            .enumerate())
        .for_each(|(k, (values, amounts))| {
            for (i, (u, amount)) in values.iter_mut().zip(amounts).enumerate() {
                let c = k * BLOCK + i;
                let v = self.voxel_of[c] as usize;
                let mut moved = 0;
                self.faces_of(&solver.face, v, |d, nb| moved -= flux(d, x[v], x[nb]));
                for link in self.links_of(c) {
                    moved -= flux(link.d as f32, x[v], w(link));
                }
                *amount += moved;
                let storage = fixed.sv * self.tissue[v];
                *u = f64::from(*u as f32 + (moved as f32 * fixed.inv_two_e) / storage);
            }
        });
        let floored = (u[..self.voxel_of.len()].par_iter_mut())
            .filter(|u| **u < 0.0)
            .map(|u| *u = 0.0)
            .count() as u64;
        let unit = 2f64.powi(-fixed.e);
        let entering = (self.links.iter())
            .map(|link| -(flux(link.d as f32, x[link.voxel], w(link)) as f64) * unit)
            .collect();
        (floored, entering)
    }

    /// The held links of the tissue cell `c`, in the order of its row.
    fn links_of(&self, c: usize) -> &[HeldLink] {
        &self.links[self.link_offsets[c] as usize..self.link_offsets[c + 1] as usize]
    }

    /// Books each held link's amount into its boundary's totals, `entering` the amount that
    /// entered its cell through each (in the order of the links): inflow where at least 0, else
    /// outflow, each boundary's links summed in the order of their keys.
    fn book(&self, totals: &mut BoundaryTotals, entering: &[f64]) {
        let boundaries = totals.inflow.len();
        let mut inflow = vec![Neumaier::default(); boundaries];
        let mut outflow = vec![Neumaier::default(); boundaries];
        for (link, &amount) in self.links.iter().zip(entering) {
            let b = link.boundary as usize;
            if amount >= 0.0 {
                inflow[b].add(amount);
            } else {
                outflow[b].add(-amount);
            }
        }
        for (total, sum) in totals.inflow.iter_mut().zip(inflow) {
            *total += sum.value();
        }
        for (total, sum) in totals.outflow.iter_mut().zip(outflow) {
            *total += sum.value();
        }
    }
}

/// What a solver reads of its diffusion's grid: the voxels, their cells and the held links.
struct Grid<'a> {
    /// The voxels along x, y and z.
    dims: [usize; 3],
    /// The tissue cell of each voxel, [`NONE`] where it is none.
    cell: &'a [u32],
    /// Whether each voxel is an unknown.
    unknown: &'a [bool],
    /// The inflow held links.
    links: &'a [HeldLink],
    /// Where each tissue cell's held links start, and their end.
    link_offsets: &'a [u32],
}

impl<R: Real> Solver<R> {
    /// The solver of the faces' conductances `face` on `n` voxels, its diagonal, storages and
    /// preconditioner set by [`Solver::set`].
    fn new(face: [Vec<R>; 3], n: usize) -> Solver<R> {
        Solver {
            face,
            diag: Vec::new(),
            volume: Vec::new(),
            multigrid: None,
            x: vec![R::ZERO; n],
            b: vec![R::ZERO; n],
            r: vec![R::ZERO; n],
            z: vec![R::ZERO; n],
            p: vec![R::ZERO; n],
            q: vec![R::ZERO; n],
        }
    }

    /// Drops the diagonal, the storages over the step and the multigrid of the step before.
    fn clear(&mut self) {
        (self.diag, self.volume, self.multigrid) = (Vec::new(), Vec::new(), None);
    }

    /// Sets the diagonal `diag`, the storages over the step `volume` and the multigrid of the
    /// V-cycle (`None` for Jacobi) of a step, dropping those of the step before first.
    fn set(&mut self, diag: Vec<R>, volume: Vec<R>, multigrid: Option<Multigrid<R>>) {
        (self.diag, self.volume) = (diag, volume);
        self.multigrid = multigrid.map(Box::new);
    }

    /// Solves the system of the values `u` after the sweep and the inflow `inflow_at_end` from
    /// `x = u'` to the tolerance `rtol`, the solution in `x`; `verify` the stop of double
    /// precision on the true residual (restarting from it where the recurrence's was below the
    /// tolerance and it is not, and with `restart_once` at the first such stop whatever it is),
    /// else the stop of single precision on the recurrence's residual. Returns whether it
    /// converged, its iterations and restarts, its residual relative to `||b||` and its residual's
    /// norm.
    fn solve(
        &mut self,
        grid: &Grid,
        u: &[f64],
        inflow_at_end: &[f64],
        rtol: f64,
        verify: bool,
        restart_once: bool,
    ) -> (bool, [u32; 2], f64, f64) {
        self.load(grid, u, inflow_at_end);
        self.true_residual(grid);
        let [b2, r2] = dots(grid, [(&self.b, &self.b), (&self.r, &self.r)]);
        let b_norm = b2.sqrt();
        let tolerance = rtol * b_norm;
        let relative = |r: f64| if b_norm > 0.0 { r / b_norm } else { r };
        let mut r_norm = r2.sqrt();
        let (mut iterations, mut restarts) = (0, 0);
        if r_norm <= tolerance {
            return (true, [iterations, restarts], relative(r_norm), r_norm);
        }
        let mut rz = self.precondition(grid);
        copy(&self.z, &mut self.p);
        loop {
            if iterations == DIFFUSION_MAX_ITERATIONS {
                return (false, [iterations, restarts], relative(r_norm), r_norm);
            }
            iterations += 1;
            matvec(grid, &self.face, &self.diag, &self.p, &mut self.q);
            let [pq] = dots(grid, [(&self.p, &self.q)]);
            if !(pq > 0.0 && rz.is_finite()) {
                return (false, [iterations, restarts], relative(r_norm), r_norm);
            }
            let alpha = rz / pq;
            axpy(R::of(alpha), &self.p, &mut self.x);
            axpy(R::of(-alpha), &self.q, &mut self.r);
            let rz_next;
            (r_norm, rz_next) = match self.multigrid {
                // Jacobi: the residual's norm and its product with the preconditioned residual in
                // one pass, the preconditioned residual made first.
                None => {
                    self.jacobi(grid);
                    let [r2, rz] = dots(grid, [(&self.r, &self.r), (&self.r, &self.z)]);
                    (r2.sqrt(), Some(rz))
                }
                Some(_) => (dots(grid, [(&self.r, &self.r)])[0].sqrt(), None),
            };
            if r_norm <= tolerance {
                if !verify {
                    return (true, [iterations, restarts], relative(r_norm), r_norm);
                }
                // The recurrence's residual drifts from the true one: the true one decides, and
                // where it is not within the tolerance the conjugate gradient restarts from it.
                self.true_residual(grid);
                r_norm = dots(grid, [(&self.r, &self.r)])[0].sqrt();
                if r_norm <= tolerance && !(restart_once && restarts == 0) {
                    return (true, [iterations, restarts], relative(r_norm), r_norm);
                }
                restarts += 1;
                rz = self.precondition(grid);
                copy(&self.z, &mut self.p);
                continue;
            }
            let rz_next = match rz_next {
                Some(rz) => rz,
                None => self.precondition(grid),
            };
            let beta = R::of(rz_next / rz);
            rz = rz_next;
            // p = z + beta p.
            (self.p.par_chunks_mut(BLOCK))
                .zip(self.z.par_chunks(BLOCK))
                .for_each(|(p, z)| {
                    for (p, &z) in p.iter_mut().zip(z) {
                        *p = z + beta * *p;
                    }
                });
        }
    }

    /// The right-hand side `b` and the first iterate `x` from the values `u` after the sweep, in
    /// the precision: `x_v = u'_c` and `b_v = (S_c / dt) u'_c` plus `D_f w_f` of each inflow held
    /// link of the cell in the order of its row, 0 where the voxel is no cell.
    fn load(&mut self, grid: &Grid, u: &[f64], inflow_at_end: &[f64]) {
        let volume = &self.volume;
        (self
            .x
            .par_chunks_mut(BLOCK)
            .zip(self.b.par_chunks_mut(BLOCK)))
        .enumerate()
        .for_each(|(k, (x, b))| {
            for (i, (x, b)) in x.iter_mut().zip(b.iter_mut()).enumerate() {
                let v = k * BLOCK + i;
                let c = grid.cell[v];
                if c == NONE {
                    (*x, *b) = (R::ZERO, R::ZERO);
                    continue;
                }
                let c = c as usize;
                let uc = R::of(u[c]);
                *x = uc;
                let mut rhs = volume[v] * uc;
                let links = grid.link_offsets[c] as usize..grid.link_offsets[c + 1] as usize;
                for link in &grid.links[links] {
                    rhs += R::of(link.d) * R::of(inflow_at_end[link.boundary as usize]);
                }
                *b = rhs;
            }
        });
    }

    /// The true residual `r = b - A x`.
    fn true_residual(&mut self, grid: &Grid) {
        matvec(grid, &self.face, &self.diag, &self.x, &mut self.q);
        (self.r.par_chunks_mut(BLOCK))
            .zip(self.b.par_chunks(BLOCK).zip(self.q.par_chunks(BLOCK)))
            .for_each(|(r, (b, q))| {
                for ((r, &b), &q) in r.iter_mut().zip(b).zip(q) {
                    *r = b - q;
                }
            });
    }

    /// The preconditioned residual `z = M r`: the residual over the diagonal, or one V-cycle on
    /// it from zero. Returns `r . z`.
    fn precondition(&mut self, grid: &Grid) -> f64 {
        match &mut self.multigrid {
            None => self.jacobi(grid),
            Some(multigrid) => {
                self.z.par_iter_mut().for_each(|z| *z = R::ZERO);
                multigrid.vcycle(&self.r, &mut self.z);
            }
        }
        dots(grid, [(&self.r, &self.z)])[0]
    }

    /// The residual over the diagonal, `z = r / diag`, 0 where the voxel is no unknown.
    fn jacobi(&mut self, grid: &Grid) {
        let unknown = grid.unknown;
        (self.z.par_chunks_mut(BLOCK).enumerate())
            .zip(self.r.par_chunks(BLOCK).zip(self.diag.par_chunks(BLOCK)))
            .for_each(|((k, z), (r, diag))| {
                for (i, ((z, &r), &diag)) in z.iter_mut().zip(r).zip(diag).enumerate() {
                    *z = if unknown[k * BLOCK + i] {
                        r / diag
                    } else {
                        R::ZERO
                    };
                }
            });
    }
}

/// The dot products of the pairs `pairs` over the unknowns of `grid` in one pass: each product
/// in double (exact of two floats), each summed in the shape of [`crate::reduce`], the bits of
/// its own [`crate::reduce::grid_sum`] of [`crate::reduce::Plain`].
fn dots<R: Real, const N: usize>(grid: &Grid, pairs: [(&[R], &[R]); N]) -> [f64; N] {
    grid_sums::<N>(grid.dims, |v| {
        let v = v as usize;
        grid.unknown[v].then(|| pairs.map(|(a, b)| a[v].wide() * b[v].wide()))
    })
}

/// The sum of the conductances of the voxel `v`'s faces and held links of `op`.
fn diffusive_sum(op: &OperatorView, v: usize) -> f64 {
    let [nx, ny, _] = op.dims;
    let stride = [1, nx, nx * ny];
    let ijk = [v % nx, v / nx % ny, v / (nx * ny)];
    let mut sum = 0.0;
    for d in 0..3 {
        if ijk[d] > 0 && op.unknown[v - stride[d]] {
            sum += op.face[d][v - stride[d]];
        }
        if ijk[d] + 1 < op.dims[d] && op.unknown[v + stride[d]] {
            sum += op.face[d][v];
        }
    }
    sum + op.held[v]
}

/// `y = A x` of the faces' conductances `face` and the diagonal `diag` on `grid`: per voxel
/// `diag_v x_v` less its neighbours' conductances times their values in the order `-x, +x, -y,
/// +y, -z, +z`, in the precision `R`, 0 where the voxel is no unknown.
fn matvec<R: Real>(grid: &Grid, face: &[Vec<R>; 3], diag: &[R], x: &[R], y: &mut [R]) {
    let [nx, ny, _] = grid.dims;
    let stride = [1, nx, nx * ny];
    (y.par_chunks_mut(BLOCK).enumerate()).for_each(|(k, y)| {
        for (i, y) in y.iter_mut().enumerate() {
            let v = k * BLOCK + i;
            if !grid.unknown[v] {
                *y = R::ZERO;
                continue;
            }
            let ijk = [v % nx, v / nx % ny, v / (nx * ny)];
            let mut off = R::ZERO;
            for d in 0..3 {
                if ijk[d] > 0 {
                    off += face[d][v - stride[d]] * x[v - stride[d]];
                }
                if ijk[d] + 1 < grid.dims[d] {
                    off += face[d][v] * x[v + stride[d]];
                }
            }
            *y = diag[v] * x[v] - off;
        }
    });
}

/// `y += a x`.
fn axpy<R: Real>(a: R, x: &[R], y: &mut [R]) {
    (y.par_chunks_mut(BLOCK).zip(x.par_chunks(BLOCK))).for_each(|(y, x)| {
        for (y, &x) in y.iter_mut().zip(x) {
            *y += a * x;
        }
    });
}

/// `to = from`.
fn copy<R: Real>(from: &[R], to: &mut [R]) {
    (to.par_chunks_mut(BLOCK).zip(from.par_chunks(BLOCK))).for_each(|(to, from)| {
        to.copy_from_slice(from);
    });
}

/// What a step's solve took and the amount that entered through each held link
/// (`Diffusion::step_links`).
type Solved = (DiffusionStats, Vec<f64>);

/// The diffusion of one step ([`crate::partition::emulate::PartedSweep::step`]): what its solve
/// took and what its held links moved in the step, per link and per boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct DiffusedStep {
    /// What the solve took.
    pub stats: DiffusionStats,
    /// The amount that entered through each held link in the step in mM um^3 (in the order of
    /// the links' keys), below 0 where it left.
    pub links: Vec<f64>,
    /// The amounts the held links moved in the step, per boundary (no continuity).
    pub totals: BoundaryTotals,
}

/// The implicit diffusion of a transport's steps so far ([`super::Transport::diffusion`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiffusionTally {
    /// The diffusion number of the transport's step ([`Diffusion::kappa`]).
    pub kappa: f64,
    /// The preconditioner at the transport's step.
    pub preconditioner: Preconditioner,
    /// The steps diffused.
    pub steps: u64,
    /// The most iterations of a step (0 before the first).
    pub max_iterations: u32,
    /// The mean iterations of a step (0 before the first).
    pub mean_iterations: f64,
    /// The conjugate gradient's restarts from its true residual over the steps
    /// ([`DiffusionStats::restarts`]).
    pub restarts: u64,
    /// The tissue cells floored at 0 over the steps ([`DiffusionStats::floored`]).
    pub floored: u64,
    /// The amount in mM um^3 the floor added over the steps, outside the balance's terms
    /// ([`DiffusionStats::floored_amount`]).
    pub floored_amount: f64,
}

/// The diffusion of the steps of a transport on the CPU, one diffusion taken to the step of each
/// step ([`Diffusion::set_step`]: a rest of the steps, a step shortened to an output or a curve
/// time or one of two halves, rebuilds the step's coefficients alone, and the next whole step
/// those of the plan's step); the amounts its held links moved since time 0, per held link (a
/// boundary face) a compensated sum over the steps of what entered and one of what left, which a
/// boundary's totals sum in the order of their keys (`TransportPlan::boundary_order`) as the
/// sweep's faces are summed; and its iterations.
#[derive(Debug)]
pub(crate) struct DiffusionSteps {
    /// The diffusion, at the step of the last step taken.
    diffusion: Diffusion,
    /// The diffusion number at the plan's step.
    kappa: f64,
    /// The preconditioner at the plan's step.
    preconditioner: Preconditioner,
    /// The amount that entered through each boundary face since time 0 in mM um^3, 0 but at the
    /// held links.
    inflow: Vec<Neumaier>,
    /// The amount that left through each boundary face since time 0 in mM um^3.
    outflow: Vec<Neumaier>,
    /// The boundary of each boundary face.
    boundary: Vec<u32>,
    /// The boundary faces in the order a boundary's totals sum them.
    order: Vec<u32>,
    /// The boundaries.
    boundaries: usize,
    /// The steps diffused.
    steps: u64,
    /// Their iterations in all.
    iterations: u64,
    /// The most iterations of a step.
    max_iterations: u32,
    /// The conjugate gradient's restarts over the steps.
    restarts: u64,
    /// The tissue cells floored at 0 over the steps.
    floored: u64,
    /// The amount the floor added over the steps.
    floored_amount: f64,
}

impl DiffusionSteps {
    /// The diffusion of the steps of `plan` in `precision`, `None` where its field does not
    /// diffuse ([`Diffusion::new`] at the plan's step).
    ///
    /// Errors: those of [`Diffusion::new`].
    pub(crate) fn new(
        plan: &TransportPlan,
        precision: Precision,
    ) -> Result<Option<DiffusionSteps>, VoxelError> {
        let Some(diffusion) = Diffusion::new(plan, plan.dt, precision)? else {
            return Ok(None);
        };
        let faces = plan.boundary_faces.len();
        Ok(Some(DiffusionSteps {
            kappa: diffusion.kappa,
            preconditioner: diffusion.preconditioner(),
            diffusion,
            inflow: vec![Neumaier::default(); faces],
            outflow: vec![Neumaier::default(); faces],
            boundary: plan.boundary_faces.iter().map(|f| f.boundary).collect(),
            order: plan.boundary_order(),
            boundaries: plan.boundaries.len(),
            steps: 0,
            iterations: 0,
            max_iterations: 0,
            restarts: 0,
            floored: 0,
            floored_amount: 0.0,
        }))
    }

    /// The diffusion of the step of `h` s from `t` of `plan`'s cells, their values `u` after the
    /// sweep: its links' amounts added to the totals since time 0, its iterations and its floor
    /// to the tally.
    ///
    /// Errors: those of [`Diffusion::new`] and [`Diffusion::step`].
    pub(crate) fn step(
        &mut self,
        plan: &TransportPlan,
        u: &mut [f64],
        t: f64,
        h: f64,
    ) -> Result<(), VoxelError> {
        let step = self.diffuse(plan, u, t, h)?;
        self.book(&step);
        Ok(())
    }

    /// The diffusion of the step of `h` s from `t` of `plan`'s cells, their values `u` after the
    /// sweep, and what it took and moved, nothing booked: a step of its own (the emulated sweep's,
    /// [`crate::partition::emulate::PartedSweep::step`]).
    ///
    /// Errors: those of [`DiffusionSteps::step`].
    pub(crate) fn diffuse(
        &mut self,
        plan: &TransportPlan,
        u: &mut [f64],
        t: f64,
        h: f64,
    ) -> Result<DiffusedStep, VoxelError> {
        self.diffuse_with(plan, t, h, |diffusion, end| diffusion.step_links(u, end))
    }

    /// [`DiffusionSteps::diffuse`] of the values `u` and their fixed-point amounts `amounts` in
    /// single precision (`Diffusion::step_fixed`).
    ///
    /// Errors: those of [`DiffusionSteps::step`].
    pub(crate) fn diffuse_fixed(
        &mut self,
        plan: &TransportPlan,
        u: &mut [f64],
        amounts: &mut [i64],
        t: f64,
        h: f64,
    ) -> Result<DiffusedStep, VoxelError> {
        self.diffuse_with(plan, t, h, |diffusion, end| {
            diffusion.step_fixed(u, amounts, end)
        })
    }

    /// The step of `h` s from `t` by `solve` of the diffusion at `h` and the inflow at the
    /// step's end, which returns what it took and each held link's amount; those booked per
    /// boundary into the step's totals.
    ///
    /// Errors: those of [`Diffusion::new`] and of `solve`.
    fn diffuse_with(
        &mut self,
        plan: &TransportPlan,
        t: f64,
        h: f64,
        solve: impl FnOnce(&mut Diffusion, &[f64]) -> Result<Solved, VoxelError>,
    ) -> Result<DiffusedStep, VoxelError> {
        let end: Vec<f64> = plan.boundaries.iter().map(|b| b.inflow.at(t + h)).collect();
        let n = end.len();
        let mut totals = BoundaryTotals {
            inflow: vec![0.0; n],
            outflow: vec![0.0; n],
            continuity: 0.0,
        };
        self.diffusion.set_step(h);
        let (stats, links) = solve(&mut self.diffusion, &end).map_err(|e| e.at(t + h))?;
        self.diffusion.book(&mut totals, &links);
        Ok(DiffusedStep {
            stats,
            links,
            totals,
        })
    }

    /// Books the step `step`, the diffusion's last, into the held links' totals since time 0
    /// (each link's amount into its face's inflow where at least 0, else into its outflow) and
    /// the tally.
    fn book(&mut self, step: &DiffusedStep) {
        let links = &self.diffusion.links;
        for (link, &amount) in links.iter().zip(&step.links) {
            let f = link.face as usize;
            if amount >= 0.0 {
                self.inflow[f].add(amount);
            } else {
                self.outflow[f].add(-amount);
            }
        }
        let stats = &step.stats;
        self.steps += 1;
        self.iterations += u64::from(stats.iterations);
        self.max_iterations = self.max_iterations.max(stats.iterations);
        self.restarts += u64::from(stats.restarts);
        self.floored += stats.floored;
        self.floored_amount += stats.floored_amount;
    }

    /// Adds the amounts the held links moved since time 0 to each boundary's `inflow` and
    /// `outflow`: per boundary a compensated sum of its faces' in the order of their keys
    /// ([`super::sweep::boundary_totals`]).
    pub(crate) fn add_totals(&self, inflow: &mut [f64], outflow: &mut [f64]) {
        let of = |f: usize| self.boundary[f] as usize;
        let n = self.boundaries;
        let entered = super::sweep::boundary_totals(n, &self.order, of, |f| self.inflow[f].value());
        let left = super::sweep::boundary_totals(n, &self.order, of, |f| self.outflow[f].value());
        for (total, x) in inflow.iter_mut().zip(entered) {
            *total += x;
        }
        for (total, x) in outflow.iter_mut().zip(left) {
            *total += x;
        }
    }

    /// Makes each step's solve in double restart once at its first convergence, for the tests of
    /// the restart ([`crate::testing::restart_the_diffusion_once_a_step`]).
    pub(crate) fn restart_once_a_step(&mut self) {
        self.diffusion.restart_once = true;
    }

    /// The tally of the steps so far.
    pub(crate) fn tally(&self) -> DiffusionTally {
        DiffusionTally {
            kappa: self.kappa,
            preconditioner: self.preconditioner,
            steps: self.steps,
            max_iterations: self.max_iterations,
            mean_iterations: if self.steps == 0 {
                0.0
            } else {
                self.iterations as f64 / self.steps as f64
            },
            restarts: self.restarts,
            floored: self.floored,
            floored_amount: self.floored_amount,
        }
    }
}
