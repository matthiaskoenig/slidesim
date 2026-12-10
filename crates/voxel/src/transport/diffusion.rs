//! The implicit diffusion of a transport's step on the CPU: after the upwind sweep has advected
//! the field ([`super::sweep`], the values `u'`), one backward Euler step of the diffusion alone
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
//! [`crate::reduce`] in their brick shape ([`grid_sum`] of [`Plain`]), preconditioned by one
//! V-cycle of the tissue multigrid of the system ([`Multigrid::of_operator`]) where the step
//! couples the cells, `kappa = dt max_c sum_f D_f / S_c` above [`KAPPA_VCYCLE`], else by the
//! diagonal (Jacobi): the vessel sets' fields (kappa about 1e-5) converge in a few iterations of
//! it and pay no V-cycle. The diagonal is the operator's ([`Operator::diagonal`]); a row `(A x)_c
//! = diag_c x_c - sum_f D_f x_nb` sums its neighbours in the order `-x, +x, -y, +y, -z, +z`. The
//! solve stops at `||r|| <= rtol ||b||` of the true residual `r = b - A x`, the tolerance of the
//! precision ([`DIFFUSION_RTOL_DOUBLE`], [`DIFFUSION_RTOL_SINGLE`]), after at most
//! [`DIFFUSION_MAX_ITERATIONS`] iterations ([`VoxelError::Diffusion`]).
//!
//! The solution is applied in flux form: each face moves `F_f = dt D_f (u''_c - w_f)` out of its
//! cell, the cell's amount `S_c u'_c - sum_f F_f` over its row in its order (the tissue faces
//! towards -z, -y, -x, +x, +y, +z, then its held links), its value that amount over its storage
//! (0 where the solve's tolerance leaves it below 0). A tissue face's flux is taken from one cell
//! and given to the other, its bits negated, so the amount changes only through the held links:
//! a held link's `-F_f` is booked as its boundary's inflow where it is at least 0, as its outflow
//! (`F_f`) where it is below, each boundary's links summed in the order of their keys
//! ([`TransportPlan::boundary_order`]).
//!
//! In single precision (R2) the solution is rounded to float and each face's flux rounded once to
//! the field's fixed point (`transport::gpu::fixed_scale`, a unit `2^-e` mM um^3), `rint(k x)`
//! of its float term `x = D_f (u''_c - w_f)` and `k = dt 2^e` as a device's sweep rounds its
//! amounts: the amounts given and taken are integers, so the balance stays exact in fixed point,
//! and a cell's value is its amount over its storage in float. The CPU computes it to the
//! tolerance of single precision with its conjugate gradient in double.
//!
//! Every sum and every cell's operations run in a fixed order and every vector operation per
//! voxel, so the results are the same bit for bit on any number of threads.

use contracts::{ContractError, Precision};
use rayon::prelude::*;

use super::plan::{FaceKind, NONE, TransportPlan};
use super::{BoundaryTotals, gpu};
use crate::VoxelError;
use crate::multigrid::{Multigrid, Operator};
use crate::partition::emulate::units;
use crate::perfusion::BLOCK;
use crate::reduce::{Accumulator, Neumaier, Plain, grid_sum};

/// The tolerance of the diffusion's solve in double precision: `||r|| <= rtol ||b||`.
pub const DIFFUSION_RTOL_DOUBLE: f64 = 1e-12;

/// The tolerance of the diffusion's solve in single precision.
pub const DIFFUSION_RTOL_SINGLE: f64 = 1e-6;

/// The most iterations of the diffusion's conjugate gradient in a step.
pub const DIFFUSION_MAX_ITERATIONS: u32 = 200;

/// The diffusion number `kappa = dt max_c sum_f D_f / S_c` above which the solve is
/// preconditioned by a V-cycle of the tissue multigrid, at or below which by Jacobi.
pub const KAPPA_VCYCLE: f64 = 0.01;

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
    /// The true residual of the solution relative to the right-hand side, `||b - A x|| / ||b||`
    /// (its absolute value where `b` is 0).
    pub residual: f64,
    /// The preconditioner.
    pub preconditioner: Preconditioner,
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
}

/// The preconditioner and its state.
#[derive(Debug)]
enum Apply {
    /// The diagonal of the system.
    Jacobi,
    /// The multigrid (boxed: its levels are many vectors).
    VCycle(Box<Multigrid>),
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
    /// The storage of each voxel's tissue cell in um^3, 0 where it is none.
    storage: Vec<f64>,
    /// The operator of the step: the faces' conductances, the held links' sums and the storages
    /// over the step.
    op: Operator,
    /// The diagonal of each voxel ([`Operator::diagonal`]).
    diag: Vec<f64>,
    /// The inflow held links of the tissue cells, in the order of the cells and then of their
    /// rows: the order of their keys.
    links: Vec<HeldLink>,
    /// Where each tissue cell's held links start in `links`, and their end.
    link_offsets: Vec<u32>,
    /// The tissue fraction of each voxel, for the storages of single precision.
    tissue: Vec<f32>,
    /// The fixed point in single precision, `None` in double.
    fixed: Option<Fixed>,
    /// The preconditioner.
    apply: Apply,
    /// The vectors of the conjugate gradient, a value per voxel: the iterate, the right-hand
    /// side, the residual, the preconditioned residual, the direction and the operator times it.
    x: Vec<f64>,
    /// The right-hand side.
    b: Vec<f64>,
    /// The residual.
    r: Vec<f64>,
    /// The preconditioned residual.
    z: Vec<f64>,
    /// The direction.
    p: Vec<f64>,
    /// The operator times the direction.
    q: Vec<f64>,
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
    /// ([`KAPPA_VCYCLE`]); in single precision the fixed point of a device's sweep of the plan
    /// (`transport::gpu::fixed_scale`). `None` for a field that does not diffuse (no face of a
    /// diffusive conductance above 0): no solve, the sweep's values are the step's. Built on the
    /// threads of the rayon pool it is called in.
    ///
    /// Errors: [`VoxelError::Contract`] for a step that is not finite and positive and, in single
    /// precision, a plan whose fixed point is refused.
    pub fn new(
        plan: &TransportPlan,
        dt: f64,
        precision: Precision,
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
        let fixed = match precision {
            Precision::Double => None,
            Precision::Single => {
                let e = gpu::fixed_scale(&gpu::FixedBounds::of_plan(plan))?;
                Some(Fixed {
                    e,
                    two_e: 2f32.powi(e),
                    inv_two_e: 2f32.powi(-e),
                    sv: (plan.porosity * plan.grid.voxel_volume_um3()) as f32,
                })
            }
        };
        let rtol = match precision {
            Precision::Double => DIFFUSION_RTOL_DOUBLE,
            Precision::Single => DIFFUSION_RTOL_SINGLE,
        };
        let dims = plan.dims;
        let n = plan.voxel_cell.len();
        let cell = plan.voxel_cell.clone();
        let mut voxel_of = vec![0usize; plan.tissue_cells];
        for (v, &c) in cell.iter().enumerate() {
            if c != NONE {
                voxel_of[c as usize] = v;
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
            let below = voxel_of[f.up as usize].min(voxel_of[f.down as usize]);
            face[d][below] = f.diffusive;
        }
        // The inflow held links of each tissue cell in the order of its row, and their sums.
        let n_faces = plan.faces.len();
        let mut links = Vec::new();
        let mut link_offsets = Vec::with_capacity(plan.tissue_cells + 1);
        let mut held = vec![0.0; n];
        for (c, &v) in voxel_of.iter().enumerate() {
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
        let volume: Vec<f64> = storage.par_iter().map(|&s| s / dt).collect();
        let op = Operator {
            dims,
            face,
            held,
            volume,
            unknown: cell.par_iter().map(|&c| c != NONE).collect(),
        };
        let diag = op.diagonal();
        // The diffusion number: dt (diag - S / dt) / S over the cells, from the sums alone.
        let kappa = (0..n)
            .into_par_iter()
            .filter(|&v| op.unknown[v])
            .map(|v| dt * diffusive_sum(&op, v) / storage[v])
            .reduce(|| 0.0, f64::max);
        let apply = if kappa > KAPPA_VCYCLE {
            Apply::VCycle(Box::new(Multigrid::of_operator(&op)))
        } else {
            Apply::Jacobi
        };
        let tissue = match fixed {
            Some(_) => (0..n)
                .into_par_iter()
                .map(|v| plan.fractions.tissue(v))
                .collect(),
            None => Vec::new(),
        };
        Ok(Some(Diffusion {
            field: plan.field.clone(),
            dims,
            dt,
            rtol,
            kappa,
            cell,
            storage,
            op,
            diag,
            links,
            link_offsets,
            tissue,
            fixed,
            apply,
            x: vec![0.0; n],
            b: vec![0.0; n],
            r: vec![0.0; n],
            z: vec![0.0; n],
            p: vec![0.0; n],
            q: vec![0.0; n],
        }))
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
        match self.apply {
            Apply::Jacobi => Preconditioner::Jacobi,
            Apply::VCycle(_) => Preconditioner::VCycle,
        }
    }

    /// One step from the values `u` after the sweep (`u'`, the cells' values in the order of
    /// [`super::Transport::state`], the tissue cells first) to the step's end, written to `u`;
    /// `inflow_at_end` the inflow concentration of each boundary at the step's end; the amounts
    /// of the held links added to `totals`' inflow and outflow of their boundaries. In single
    /// precision each cell's amount is its fixed point's of its value, `rint(2^e S u)`
    /// ([`Diffusion::step_fixed`]). Runs on the threads of the rayon pool it is called in.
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
        match self.fixed {
            None => {
                let stats = self.solve(u, inflow_at_end)?;
                self.apply_double(u, inflow_at_end, totals);
                Ok(stats)
            }
            Some(fixed) => {
                let mut amounts = vec![0i64; self.link_offsets.len() - 1];
                let of_values = self.each_cell_voxel(|c, v| {
                    let storage = fixed.sv * self.tissue[v];
                    (c, units(storage * u[c] as f32, fixed.two_e))
                });
                for (c, amount) in of_values {
                    amounts[c] = amount;
                }
                self.step_fixed(u, &mut amounts, inflow_at_end, totals)
            }
        }
    }

    /// [`Diffusion::step`] in single precision on the fixed-point amounts `amounts` of the tissue
    /// cells (a unit `2^-e` mM um^3), which the step's fluxes change in integers: the amounts of
    /// the emulated sweep of a device ([`crate::partition::emulate`]). Each value becomes its
    /// cell's amount over its storage in float.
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
        totals: &mut BoundaryTotals,
    ) -> Result<DiffusionStats, VoxelError> {
        let fixed = self
            .fixed
            .expect("a step in fixed point is one of single precision");
        let stats = self.solve(u, inflow_at_end)?;
        self.apply_fixed(fixed, u, amounts, inflow_at_end, totals);
        Ok(stats)
    }

    /// `f(c, v)` of each tissue cell `c` and its voxel `v`, collected in the order of the voxels.
    fn each_cell_voxel<T: Send>(&self, f: impl Fn(usize, usize) -> T + Sync) -> Vec<T> {
        (self.cell.par_iter().enumerate())
            .filter(|(_, c)| **c != NONE)
            .map(|(v, &c)| f(c as usize, v))
            .collect()
    }

    /// Solves the step's system from the values `u` after the sweep, the solution in `x`.
    ///
    /// Errors: [`VoxelError::Diffusion`] where it does not reach its tolerance.
    fn solve(&mut self, u: &[f64], inflow_at_end: &[f64]) -> Result<DiffusionStats, VoxelError> {
        let preconditioner = self.preconditioner();
        self.load(u, inflow_at_end);
        let b_norm = self.norm(&self.b);
        let tolerance = self.rtol * b_norm;
        let relative = |r: f64| if b_norm > 0.0 { r / b_norm } else { r };
        self.true_residual();
        let mut r_norm = self.norm(&self.r);
        let mut iterations = 0;
        if r_norm <= tolerance {
            return Ok(DiffusionStats {
                iterations,
                residual: relative(r_norm),
                preconditioner,
            });
        }
        self.precondition();
        copy(&self.z, &mut self.p);
        let mut rz = self.dot(&self.r, &self.z);
        loop {
            if iterations == DIFFUSION_MAX_ITERATIONS {
                return Err(VoxelError::Diffusion {
                    field: self.field.clone(),
                    iterations,
                    residual: relative(r_norm),
                });
            }
            iterations += 1;
            matvec(&self.op, &self.diag, &self.p, &mut self.q);
            let pq = self.dot(&self.p, &self.q);
            if !(pq > 0.0 && rz.is_finite()) {
                return Err(VoxelError::Diffusion {
                    field: self.field.clone(),
                    iterations,
                    residual: relative(r_norm),
                });
            }
            let alpha = rz / pq;
            axpy(alpha, &self.p, &mut self.x);
            axpy(-alpha, &self.q, &mut self.r);
            r_norm = self.norm(&self.r);
            if r_norm <= tolerance {
                // The recurrence's residual drifts from the true one: the true one decides, and
                // where it is not within the tolerance the conjugate gradient restarts from it.
                self.true_residual();
                r_norm = self.norm(&self.r);
                if r_norm <= tolerance {
                    return Ok(DiffusionStats {
                        iterations,
                        residual: relative(r_norm),
                        preconditioner,
                    });
                }
                self.precondition();
                copy(&self.z, &mut self.p);
                rz = self.dot(&self.r, &self.z);
                continue;
            }
            self.precondition();
            let rz_next = self.dot(&self.r, &self.z);
            let beta = rz_next / rz;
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

    /// The right-hand side `b` and the first iterate `x` of the step from the values `u` after
    /// the sweep: `x_v = u'_c` and `b_v = (S_c / dt) u'_c` plus `D_f w_f` of each inflow held
    /// link of the cell in the order of its row, 0 where the voxel is no cell.
    fn load(&mut self, u: &[f64], inflow_at_end: &[f64]) {
        let (cell, volume) = (&self.cell, &self.op.volume);
        let (links, offsets) = (&self.links, &self.link_offsets);
        (self
            .x
            .par_chunks_mut(BLOCK)
            .zip(self.b.par_chunks_mut(BLOCK)))
        .enumerate()
        .for_each(|(k, (x, b))| {
            for (i, (x, b)) in x.iter_mut().zip(b.iter_mut()).enumerate() {
                let v = k * BLOCK + i;
                let c = cell[v];
                if c == NONE {
                    (*x, *b) = (0.0, 0.0);
                    continue;
                }
                let c = c as usize;
                *x = u[c];
                let mut rhs = volume[v] * u[c];
                for link in &links[offsets[c] as usize..offsets[c + 1] as usize] {
                    rhs += link.d * inflow_at_end[link.boundary as usize];
                }
                *b = rhs;
            }
        });
    }

    /// The true residual `r = b - A x`.
    fn true_residual(&mut self) {
        matvec(&self.op, &self.diag, &self.x, &mut self.q);
        (self.r.par_chunks_mut(BLOCK))
            .zip(self.b.par_chunks(BLOCK).zip(self.q.par_chunks(BLOCK)))
            .for_each(|(r, (b, q))| {
                for ((r, &b), &q) in r.iter_mut().zip(b).zip(q) {
                    *r = b - q;
                }
            });
    }

    /// The preconditioned residual `z = M r`: the residual over the diagonal (0 where the voxel
    /// is no unknown), or one V-cycle on it from zero.
    fn precondition(&mut self) {
        match &mut self.apply {
            Apply::Jacobi => {
                (self.z.par_chunks_mut(BLOCK))
                    .zip(self.r.par_chunks(BLOCK).zip(self.diag.par_chunks(BLOCK)))
                    .for_each(|(z, (r, diag))| {
                        for ((z, &r), &diag) in z.iter_mut().zip(r).zip(diag) {
                            *z = if diag > 0.0 { r / diag } else { 0.0 };
                        }
                    });
            }
            Apply::VCycle(multigrid) => {
                self.z.par_iter_mut().for_each(|z| *z = 0.0);
                multigrid.vcycle(&self.r, &mut self.z);
            }
        }
    }

    /// The dot product of `a` and `b` over the unknowns, a sum of the shape of [`crate::reduce`].
    fn dot(&self, a: &[f64], b: &[f64]) -> f64 {
        let unknown = &self.op.unknown;
        grid_sum::<Plain>(self.dims, |v| {
            let v = v as usize;
            unknown[v].then(|| a[v] * b[v])
        })
        .value()
    }

    /// The 2-norm of `a` over the unknowns.
    fn norm(&self, a: &[f64]) -> f64 {
        self.dot(a, a).sqrt()
    }

    /// The flux of the tissue face between the voxels `v` and `nb` of the conductance `d` out of
    /// `v` in double, `dt D (x_v - x_nb)` of the solution `x`.
    fn face_flux(&self, d: f64, v: usize, nb: usize) -> f64 {
        self.dt * (d * (self.x[v] - self.x[nb]))
    }

    /// Calls `each(d, nb)` with each tissue face of the voxel `v` of a conductance above 0 and
    /// its neighbour, in the order of its row.
    fn faces_of(&self, v: usize, mut each: impl FnMut(f64, usize)) {
        let [nx, ny, _] = self.dims;
        let stride = [1, nx, nx * ny];
        let ijk = [v % nx, v / nx % ny, v / (nx * ny)];
        for (d, above) in ROW {
            if above {
                if ijk[d] + 1 < self.dims[d] {
                    let g = self.op.face[d][v];
                    if g > 0.0 {
                        each(g, v + stride[d]);
                    }
                }
            } else if ijk[d] > 0 {
                let g = self.op.face[d][v - stride[d]];
                if g > 0.0 {
                    each(g, v - stride[d]);
                }
            }
        }
    }

    /// Applies the solution in double: each cell's amount `S_c u'_c` less its faces' and its
    /// held links' fluxes in the order of its row, its value that amount over its storage (0
    /// below 0); the held links' amounts booked into `totals`.
    fn apply_double(&self, u: &mut [f64], inflow_at_end: &[f64], totals: &mut BoundaryTotals) {
        let values = self.each_cell_voxel(|c, v| {
            let mut amount = self.storage[v] * u[c];
            self.faces_of(v, |d, nb| amount -= self.face_flux(d, v, nb));
            for link in self.links_of(c) {
                amount -= self.dt * (link.d * (self.x[v] - inflow_at_end[link.boundary as usize]));
            }
            let value = amount / self.storage[v];
            (c, if value < 0.0 { 0.0 } else { value })
        });
        for (c, value) in values {
            u[c] = value;
        }
        self.book(totals, |link| {
            -(self.dt * (link.d * (self.x[link.voxel] - inflow_at_end[link.boundary as usize])))
        });
    }

    /// Applies the solution in single precision: each face's flux in units of the fixed point,
    /// `rint(k D (u''_c - w_f))` in float with `k = dt 2^e`, taken from each cell's amount in the
    /// order of its row; its value its amount over its storage in float (0 below 0); the held
    /// links' units booked into `totals`.
    fn apply_fixed(
        &self,
        fixed: Fixed,
        u: &mut [f64],
        amounts: &mut [i64],
        inflow_at_end: &[f64],
        totals: &mut BoundaryTotals,
    ) {
        let k = self.dt as f32 * fixed.two_e;
        let x = |v: usize| self.x[v] as f32;
        let w = |link: &HeldLink| inflow_at_end[link.boundary as usize] as f32;
        let flux = |d: f64, a: f32, b: f32| units(d as f32 * (a - b), k);
        let new = self.each_cell_voxel(|c, v| {
            let mut amount = amounts[c];
            self.faces_of(v, |d, nb| amount -= flux(d, x(v), x(nb)));
            for link in self.links_of(c) {
                amount -= flux(link.d, x(v), w(link));
            }
            let storage = fixed.sv * self.tissue[v];
            let value = (amount as f32 * fixed.inv_two_e) / storage;
            (c, amount, if value < 0.0 { 0.0 } else { value })
        });
        for (c, amount, value) in new {
            amounts[c] = amount;
            u[c] = f64::from(value);
        }
        let unit = 2f64.powi(-fixed.e);
        self.book(totals, |link| {
            -(flux(link.d, x(link.voxel), w(link)) as f64) * unit
        });
    }

    /// The held links of the tissue cell `c`, in the order of its row.
    fn links_of(&self, c: usize) -> &[HeldLink] {
        &self.links[self.link_offsets[c] as usize..self.link_offsets[c + 1] as usize]
    }

    /// Books each held link's amount into its boundary's totals, `entering(link)` the amount
    /// that entered its cell through it: inflow where at least 0, else outflow, each boundary's
    /// links summed in the order of their keys.
    fn book(&self, totals: &mut BoundaryTotals, entering: impl Fn(&HeldLink) -> f64) {
        let boundaries = totals.inflow.len();
        let mut inflow = vec![Neumaier::default(); boundaries];
        let mut outflow = vec![Neumaier::default(); boundaries];
        for link in &self.links {
            let amount = entering(link);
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

/// The sum of the conductances of the voxel `v`'s faces and held links of `op`.
fn diffusive_sum(op: &Operator, v: usize) -> f64 {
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

/// `y = A x` of the operator `op` with its diagonal `diag`: per voxel `diag_v x_v` less its
/// neighbours' conductances times their values in the order `-x, +x, -y, +y, -z, +z`, 0 where the
/// voxel is no unknown.
fn matvec(op: &Operator, diag: &[f64], x: &[f64], y: &mut [f64]) {
    let [nx, ny, _] = op.dims;
    let stride = [1, nx, nx * ny];
    (y.par_chunks_mut(BLOCK).enumerate()).for_each(|(k, y)| {
        for (i, y) in y.iter_mut().enumerate() {
            let v = k * BLOCK + i;
            if !op.unknown[v] {
                *y = 0.0;
                continue;
            }
            let ijk = [v % nx, v / nx % ny, v / (nx * ny)];
            let mut off = 0.0;
            for d in 0..3 {
                if ijk[d] > 0 {
                    off += op.face[d][v - stride[d]] * x[v - stride[d]];
                }
                if ijk[d] + 1 < op.dims[d] {
                    off += op.face[d][v] * x[v + stride[d]];
                }
            }
            *y = diag[v] * x[v] - off;
        }
    });
}

/// `y += a x`.
fn axpy(a: f64, x: &[f64], y: &mut [f64]) {
    (y.par_chunks_mut(BLOCK).zip(x.par_chunks(BLOCK))).for_each(|(y, x)| {
        for (y, &x) in y.iter_mut().zip(x) {
            *y += a * x;
        }
    });
}

/// `to = from`.
fn copy(from: &[f64], to: &mut [f64]) {
    (to.par_chunks_mut(BLOCK).zip(from.par_chunks(BLOCK))).for_each(|(to, from)| {
        to.copy_from_slice(from);
    });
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
}

/// The diffusion of the steps of a transport on the CPU: at the plan's step and at the last
/// other step a rest of the steps took (a step shortened to an output or a curve time, or one
/// of two halves), built when it first comes; the amounts its held links moved since time 0 per
/// boundary, compensated sums over the steps; and its iterations.
#[derive(Debug)]
pub(crate) struct DiffusionSteps {
    /// The diffusion at the plan's step.
    at_dt: Diffusion,
    /// The diffusion at the last other step taken.
    rest: Option<Diffusion>,
    /// The precision of both.
    precision: Precision,
    /// The amount that entered through each boundary's held links since time 0 in mM um^3.
    inflow: Vec<Neumaier>,
    /// The amount that left through each boundary's held links since time 0 in mM um^3.
    outflow: Vec<Neumaier>,
    /// The steps diffused.
    steps: u64,
    /// Their iterations in all.
    iterations: u64,
    /// The most iterations of a step.
    max_iterations: u32,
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
        let Some(at_dt) = Diffusion::new(plan, plan.dt, precision)? else {
            return Ok(None);
        };
        let n = plan.boundaries.len();
        Ok(Some(DiffusionSteps {
            at_dt,
            rest: None,
            precision,
            inflow: vec![Neumaier::default(); n],
            outflow: vec![Neumaier::default(); n],
            steps: 0,
            iterations: 0,
            max_iterations: 0,
        }))
    }

    /// The diffusion of `plan` at the step `h`: the plan's, or the rest's, built anew where its
    /// step is another.
    ///
    /// Errors: those of [`Diffusion::new`].
    fn at(&mut self, plan: &TransportPlan, h: f64) -> Result<&mut Diffusion, VoxelError> {
        if h.to_bits() == self.at_dt.dt.to_bits() {
            return Ok(&mut self.at_dt);
        }
        if self
            .rest
            .as_ref()
            .is_none_or(|r| r.dt.to_bits() != h.to_bits())
        {
            self.rest = Diffusion::new(plan, h, self.precision)?;
        }
        Ok(self
            .rest
            .as_mut()
            .expect("a field that diffuses at its step diffuses at any"))
    }

    /// The diffusion of the step of `h` s from `t` of `plan`'s cells, their values `u` after the
    /// sweep: its links' amounts added to the totals, its iterations to the tally.
    ///
    /// Errors: those of [`Diffusion::new`] and [`Diffusion::step`].
    pub(crate) fn step(
        &mut self,
        plan: &TransportPlan,
        u: &mut [f64],
        t: f64,
        h: f64,
    ) -> Result<(), VoxelError> {
        self.step_with(plan, t, h, |diffusion, end, totals| {
            diffusion.step(u, end, totals)
        })
    }

    /// [`DiffusionSteps::step`] of the values `u` and their fixed-point amounts `amounts` in
    /// single precision ([`Diffusion::step_fixed`]).
    ///
    /// Errors: those of [`DiffusionSteps::step`].
    pub(crate) fn step_fixed(
        &mut self,
        plan: &TransportPlan,
        u: &mut [f64],
        amounts: &mut [i64],
        t: f64,
        h: f64,
    ) -> Result<(), VoxelError> {
        self.step_with(plan, t, h, |diffusion, end, totals| {
            diffusion.step_fixed(u, amounts, end, totals)
        })
    }

    /// The step of `h` s from `t` by `solve` of the diffusion at `h`, the inflow at the step's
    /// end and the step's totals.
    ///
    /// Errors: those of [`Diffusion::new`] and of `solve`.
    fn step_with(
        &mut self,
        plan: &TransportPlan,
        t: f64,
        h: f64,
        solve: impl FnOnce(
            &mut Diffusion,
            &[f64],
            &mut BoundaryTotals,
        ) -> Result<DiffusionStats, VoxelError>,
    ) -> Result<(), VoxelError> {
        let end: Vec<f64> = plan.boundaries.iter().map(|b| b.inflow.at(t + h)).collect();
        let n = end.len();
        let mut totals = BoundaryTotals {
            inflow: vec![0.0; n],
            outflow: vec![0.0; n],
            continuity: 0.0,
        };
        let stats = solve(self.at(plan, h)?, &end, &mut totals)?;
        for (sum, x) in self.inflow.iter_mut().zip(&totals.inflow) {
            sum.add(*x);
        }
        for (sum, x) in self.outflow.iter_mut().zip(&totals.outflow) {
            sum.add(*x);
        }
        self.steps += 1;
        self.iterations += u64::from(stats.iterations);
        self.max_iterations = self.max_iterations.max(stats.iterations);
        Ok(())
    }

    /// Adds the amounts the held links moved since time 0 to each boundary's `inflow` and
    /// `outflow`.
    pub(crate) fn add_totals(&self, inflow: &mut [f64], outflow: &mut [f64]) {
        for (total, sum) in inflow.iter_mut().zip(&self.inflow) {
            *total += sum.value();
        }
        for (total, sum) in outflow.iter_mut().zip(&self.outflow) {
            *total += sum.value();
        }
    }

    /// The tally of the steps so far.
    pub(crate) fn tally(&self) -> DiffusionTally {
        DiffusionTally {
            kappa: self.at_dt.kappa,
            preconditioner: self.at_dt.preconditioner(),
            steps: self.steps,
            max_iterations: self.max_iterations,
            mean_iterations: if self.steps == 0 {
                0.0
            } else {
                self.iterations as f64 / self.steps as f64
            },
        }
    }
}
