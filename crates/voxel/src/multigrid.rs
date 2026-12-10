//! The geometric multigrid of the tissue's voxels, on the CPU in double: a preconditioner of the
//! systems on the voxels of a grid with two-point couplings between neighbours, which an
//! [`Operator`] describes. The perfusion's pressures (the tissue block, the nodes of the trees held
//! at 0, the beads and the wells as diagonal terms, [`Multigrid::new`]) and the transport's
//! implicit diffusion (the faces' diffusive conductances, the arterial and portal bead links as
//! held faces, the storages over the step as volume terms, [`crate::transport::Diffusion`]) share
//! it.
//!
//! Cell centred with coarsening by 2 along each axis ([`level_dims`]): a level of `n` cells along
//! an axis has `ceil(n / 2)` coarse cells along it, the last of which has a single child where
//! `n` is odd, down to a level of at most 8 cells along each axis. Nothing is padded: the coarse
//! cells are those of the grid padded to a multiple of `2^levels` with voxels that are no
//! unknowns, without storing the padding (whose cells and faces are all 0), so the V-cycle is
//! that of the padded grid at the memory of the grid. Every axis is coarsened on every level,
//! the short ones too (down to 1 cell): the coarse cells stay cubes, so their conductances stay
//! isotropic and the point red-black smoother smooths (semi-coarsening, which stops a short axis,
//! makes the coarse levels anisotropic, 4 times more per level across the stopped axis, which a
//! point smoother does not smooth). A coarse face's conductance is half the sum of the fine faces
//! on it, up to 4 (the conductance of the coarse cells' distance for a constant coefficient). An
//! axis of one voxel (a grid one voxel thick, the 2D lobule) stays one cell on every level
//! (`ceil(1 / 2) = 1`): its coarse faces lie on two fine faces each, and half their sum is again
//! the conductance of the coarse cells' distance through the same thickness. The terms of the
//! diagonal that couple to no other unknown are restricted by what they are: the volume terms
//! ([`Operator::volume`], the wells, the storages over the step) as the sum of the children's;
//! the faces to held voxels ([`Operator::held`], the beads) as that sum at the first coarsening
//! (the held voxels are cells of the finest level beside the free ones, and the sum is the
//! conductance of a planar held face to the coarse cell's free half) and as half the sum below,
//! like the faces. Summed on every level, they grow by 4 per level against the faces' 2 and the
//! V-cycle slows with the levels (a residual factor of 0.25, 0.38 and 0.49 per cycle on 32^3,
//! 64^3 and 128^3 voxels held at two faces, against 0.14, 0.16 and 0.17 here).
//!
//! Restriction sums the children's residuals (8, or fewer in a last cell) and prolongation adds
//! the coarse correction to each child, its transpose. Smoothing is red-black Gauss-Seidel, 2
//! sweeps (red, black, red, black) before the coarse correction and 2 in the reverse order after.
//! The coarsest level takes 101 half sweeps of alternating colours, red first and last: a
//! palindrome, so symmetric, of 50.5 sweeps. 25.5 (the 50 sweeps of alternating order of the
//! design, whose repeated colours at the turns do nothing) left the factor at 0.22 on 64^3. The
//! V-cycle from zero is so a symmetric positive definite operator, a preconditioner for the
//! conjugate gradient.
//!
//! Each half sweep computes the new values of one colour from the other colour's into a scratch
//! array and copies them back, one layer of cells at a time on the threads of the rayon pool: a
//! cell's update reads no cell of its own colour, so the result does not depend on the threads.

use rayon::prelude::*;

use crate::PerfusionProblem;
use crate::perfusion::{BLOCK, Tissue};

/// The most cells along each axis of the coarsest level.
pub(crate) const COARSEST: usize = 8;

/// The half sweeps of the coarsest level, alternating colours from red to red: 50.5 sweeps.
pub(crate) const COARSEST_HALF_SWEEPS: usize = 101;

/// The sweeps before and after each coarse correction.
pub(crate) const SMOOTHING_SWEEPS: usize = 2;

/// A symmetric operator on the voxels of a grid that a [`Multigrid`] preconditions: a value per
/// voxel in the order of [`crate::Grid::index`], the unknowns coupled to their neighbours by
/// their faces' conductances, the row of an unknown `c`
///
/// ```text
/// (A x)_c = (sum_f G_f + held_c + volume_c) x_c - sum_f G_f x_nb
/// ```
///
/// over the faces `f` to the neighbouring unknowns `nb`. A voxel that is no unknown has no row.
#[derive(Debug, Clone, PartialEq)]
pub struct Operator {
    /// The voxels of the grid along x, y and z.
    pub dims: [usize; 3],
    /// The conductance between each voxel and its neighbour along `+d`, read where both are
    /// unknowns (0 elsewhere and on the upper faces).
    pub face: [Vec<f64>; 3],
    /// The part of the diagonal from the faces to held voxels, whose far side is held (the
    /// beads): it scales as a face on the coarse levels.
    pub held: Vec<f64>,
    /// The part of the diagonal from volume terms (the wells' conductances, the storage over the
    /// step): it scales as a sum on the coarse levels. Empty for none.
    pub volume: Vec<f64>,
    /// Whether each voxel is an unknown.
    pub unknown: Vec<bool>,
}

impl Operator {
    /// The diagonal of each voxel, 0 for a voxel that is no unknown: its faces' conductances to
    /// the neighbouring unknowns in the order `-x, +x, -y, +y, -z, +z`, then its held part, then
    /// its volume part, one layer of voxels at a time on the threads of the rayon pool.
    pub fn diagonal(&self) -> Vec<f64> {
        self.view().diagonal()
    }

    /// The operator's arrays, borrowed.
    pub(crate) fn view(&self) -> OperatorView<'_> {
        OperatorView {
            dims: self.dims,
            face: &self.face,
            held: &self.held,
            volume: &self.volume,
            unknown: &self.unknown,
        }
    }
}

/// An [`Operator`] of borrowed arrays: the implicit diffusion builds its multigrid at another
/// step from the arrays it holds, without a copy of them.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OperatorView<'a> {
    /// The voxels of the grid along x, y and z.
    pub(crate) dims: [usize; 3],
    /// [`Operator::face`].
    pub(crate) face: &'a [Vec<f64>; 3],
    /// [`Operator::held`].
    pub(crate) held: &'a [f64],
    /// [`Operator::volume`].
    pub(crate) volume: &'a [f64],
    /// [`Operator::unknown`].
    pub(crate) unknown: &'a [bool],
}

impl OperatorView<'_> {
    /// [`Operator::diagonal`].
    pub(crate) fn diagonal(&self) -> Vec<f64> {
        diagonal_of(self.dims, self.face, self.held, self.volume, self.unknown)
    }
}

/// The diagonal of each voxel of a grid of `dims` voxels in the precision `R`, 0 for a voxel that
/// is no unknown of `unknown`: from 0 its faces' conductances `face` to the neighbouring unknowns
/// in the order `-x, +x, -y, +y, -z, +z`, then its held part `held`, then its volume part
/// `volume` (empty for none), each sum in `R`, one layer of voxels at a time on the threads of the
/// rayon pool ([`Operator::diagonal`] in double; the implicit diffusion's in single, which a
/// device repeats in `float`).
pub(crate) fn diagonal_of<R: Real>(
    dims: [usize; 3],
    face: &[Vec<R>; 3],
    held: &[R],
    volume: &[R],
    unknown: &[bool],
) -> Vec<R> {
    let [nx, ny, nz] = dims;
    let layer = nx * ny;
    let mut diag = vec![R::ZERO; layer * nz];
    diag.par_chunks_mut(layer).enumerate().for_each(|(k, out)| {
        let stride = [1, nx, layer];
        for j in 0..ny {
            for i in 0..nx {
                let at = i + nx * j + layer * k;
                if !unknown[at] {
                    continue;
                }
                let ijk = [i, j, k];
                let mut sum = R::ZERO;
                for d in 0..3 {
                    if ijk[d] > 0 && unknown[at - stride[d]] {
                        sum += face[d][at - stride[d]];
                    }
                    if ijk[d] + 1 < dims[d] && unknown[at + stride[d]] {
                        sum += face[d][at];
                    }
                }
                sum += held[at];
                sum += volume.get(at).copied().unwrap_or(R::ZERO);
                out[i + nx * j] = sum;
            }
        }
    });
    diag
}

/// The multigrid of an [`Operator`] on the voxels of a grid ([`Multigrid::of_operator`]), the
/// perfusion's tissue block among them ([`Multigrid::new`]).
#[derive(Debug, Clone)]
pub struct Multigrid<R: Real = f64> {
    /// The levels from the finest, the problem's grid, to the coarsest.
    levels: Vec<Level<R>>,
}

/// One level of the multigrid.
#[derive(Debug, Clone)]
struct Level<R: Real> {
    /// The cells along each axis.
    dims: [usize; 3],
    /// The diagonal of each cell, 0 for a cell that is no unknown.
    diag: Vec<R>,
    /// The conductance between each cell and its neighbour along `+d`, 0 where either is no
    /// unknown and on the upper faces.
    face: [Vec<R>; 3],
    /// The iterate.
    x: Vec<R>,
    /// The right-hand side.
    b: Vec<R>,
    /// The residual, and the new values of a half sweep.
    scratch: Vec<R>,
}

/// The precision of a multigrid's levels and cycles: `f64`, or `f32` for single precision
/// (the implicit diffusion's, `Multigrid::of_finest`).
pub trait Real:
    Copy
    + Default
    + PartialOrd
    + Send
    + Sync
    + std::fmt::Debug
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::AddAssign
    + 'static
{
    /// 0.
    const ZERO: Self;

    /// `x` rounded to the precision.
    fn of(x: f64) -> Self;

    /// The value in double, exact.
    fn wide(self) -> f64;

    /// `values` rounded to the precision: themselves in double, no copy.
    fn of_vec(values: Vec<f64>) -> Vec<Self>;
}

impl Real for f64 {
    const ZERO: f64 = 0.0;

    fn of(x: f64) -> f64 {
        x
    }

    fn wide(self) -> f64 {
        self
    }

    fn of_vec(values: Vec<f64>) -> Vec<f64> {
        values
    }
}

impl Real for f32 {
    const ZERO: f32 = 0.0;

    fn of(x: f64) -> f32 {
        x as f32
    }

    fn wide(self) -> f64 {
        f64::from(self)
    }

    fn of_vec(values: Vec<f64>) -> Vec<f32> {
        values.par_iter().map(|&x| x as f32).collect()
    }
}

impl Multigrid<f64> {
    /// The multigrid of the tissue block of `problem`, built on the threads of the rayon pool it
    /// is called in.
    pub fn new(problem: &PerfusionProblem) -> Multigrid {
        let well_g = crate::perfusion::cpu::well_diagonal(problem);
        Multigrid::of_operator(&Tissue::new(problem, well_g).operator(problem))
    }

    /// The multigrid of the operator `op`, built on the threads of the rayon pool it is called
    /// in: its finest level the operator itself ([`Operator::diagonal`]), each coarser level as
    /// the module says.
    ///
    /// # Panics
    ///
    /// Where an array of `op` is not a value per voxel of its grid (its volume part may be empty).
    pub fn of_operator(op: &Operator) -> Multigrid {
        Multigrid::of_view(op.view())
    }

    /// [`Multigrid::of_operator`] of borrowed arrays.
    ///
    /// # Panics
    ///
    /// Those of [`Multigrid::of_operator`].
    pub(crate) fn of_view(op: OperatorView<'_>) -> Multigrid {
        let dims = op.dims;
        let n: usize = dims.iter().product();
        assert!(
            op.face.iter().all(|f| f.len() == n)
                && op.held.len() == n
                && op.unknown.len() == n
                && (op.volume.is_empty() || op.volume.len() == n),
            "an operator's arrays are a value per voxel"
        );
        let face = open_faces(dims, op.face, op.unknown);
        Multigrid::of_finest(
            dims,
            face,
            op.diagonal(),
            op.held.to_vec(),
            op.volume.to_vec(),
        )
    }
}

/// The faces of `face` of a grid of `dims` voxels that join two unknowns of `unknown` (0
/// elsewhere and on the upper faces), one layer of voxels at a time on the threads of the rayon
/// pool: the finest level's.
pub(crate) fn open_faces<R: Real>(
    dims: [usize; 3],
    face: &[Vec<R>; 3],
    unknown: &[bool],
) -> [Vec<R>; 3] {
    let n: usize = dims.iter().product();
    let layer = dims[0] * dims[1];
    let mut open: [Vec<R>; 3] = std::array::from_fn(|_| vec![R::ZERO; n]);
    let [f0, f1, f2] = &mut open;
    (
        f0.par_chunks_mut(layer),
        f1.par_chunks_mut(layer),
        f2.par_chunks_mut(layer),
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(k, (f0, f1, f2))| {
            let stride = [1, dims[0], layer];
            for j in 0..dims[1] {
                for i in 0..dims[0] {
                    let at = i + dims[0] * (j + dims[1] * k);
                    let ijk = [i, j, k];
                    for (d, out) in [&mut *f0, &mut *f1, &mut *f2].into_iter().enumerate() {
                        let joined = ijk[d] + 1 < dims[d] && unknown[at] && unknown[at + stride[d]];
                        if joined {
                            out[i + dims[0] * j] = face[d][at];
                        }
                    }
                }
            }
        });
    open
}

impl<R: Real> Multigrid<R> {
    /// The multigrid of the finest level of `dims` voxels of the faces `face` (0 where they do
    /// not join two unknowns, [`open_faces`]) and the diagonal `diag` (0 for a voxel that is no
    /// unknown), with the faces to held voxels `held` and the volume terms `volume` (empty for
    /// none) of its diagonal, in the precision `R`, built on the threads of the rayon pool it is
    /// called in: each coarser level from the one before as the module says, its sums in double
    /// of the finer level's coefficients as `R` holds them, each rounded to `R` once. In double
    /// the multigrid of the operator ([`Multigrid::of_operator`]); in single precision the
    /// coefficients of every level are those of a device that builds each level from the one
    /// before it held in `float` (the implicit diffusion's single precision,
    /// [`crate::transport::Diffusion`]).
    pub(crate) fn of_finest(
        dims: [usize; 3],
        face: [Vec<R>; 3],
        diag: Vec<R>,
        held: Vec<R>,
        volume: Vec<R>,
    ) -> Multigrid<R> {
        let all = level_dims(dims);
        let n: usize = dims.iter().product();
        let finest = Level {
            dims,
            diag,
            face,
            x: vec![R::ZERO; n],
            b: vec![R::ZERO; n],
            scratch: vec![R::ZERO; n],
        };
        let (mut held, mut volume) = (held, volume);
        let mut levels = vec![finest];
        for _ in 1..all.len() {
            let fine = levels.last().expect("the finest level");
            // The held voxels are cells of the finest level, beside the free voxels; on the
            // coarser levels the held faces lie inside the cells and scale as the faces.
            let held_scale = if levels.len() == 1 { 1.0 } else { 0.5 };
            let (coarse, coarse_held, coarse_volume) = fine.coarsen(&held, held_scale, &volume);
            (held, volume) = (coarse_held, coarse_volume);
            levels.push(coarse);
        }
        Multigrid { levels }
    }
}

impl<R: Real> Multigrid<R> {
    /// One V-cycle on `A x = rhs` from the iterate `x`, both a value per voxel of the operator's
    /// grid in the order of [`crate::Grid::index`]: `A` the operator, `x` updated in place
    /// where the voxel is an unknown. Runs on the threads of the rayon pool it is called in.
    ///
    /// Panics if `rhs` or `x` is not a value per voxel.
    pub fn vcycle(&mut self, rhs: &[R], x: &mut [R]) {
        self.levels[0].load(rhs, x);
        Multigrid::cycle(&mut self.levels);
        x.par_chunks_mut(BLOCK)
            .zip(self.levels[0].x.par_chunks(BLOCK))
            .for_each(|(x, level)| x.copy_from_slice(level));
    }

    /// The residual `rhs - A x` of the operator `A`, 0 where the voxel is no unknown, a value per
    /// voxel of the operator's grid.
    ///
    /// Panics if `rhs` or `x` is not a value per voxel.
    pub fn residual(&self, rhs: &[R], x: &[R]) -> Vec<R> {
        let mut level = self.levels[0].clone();
        level.load(rhs, x);
        level.residual();
        level.scratch
    }

    /// The V-cycle of the first of `levels` on its right-hand side from its iterate, the coarser
    /// levels below it.
    fn cycle(levels: &mut [Level<R>]) {
        let (level, coarser) = levels.split_first_mut().expect("a level");
        let Some(coarse) = coarser.first_mut() else {
            for half in 0..COARSEST_HALF_SWEEPS {
                level.half_sweep(half % 2);
            }
            return;
        };
        for _ in 0..SMOOTHING_SWEEPS {
            level.sweep(false);
        }
        level.residual();
        level.restrict(coarse);
        coarse.x.fill(R::ZERO);
        Multigrid::cycle(coarser);
        level.prolong(&coarser[0]);
        for _ in 0..SMOOTHING_SWEEPS {
            level.sweep(true);
        }
    }
}

/// The cells along each axis of each level of the multigrid of a grid of `dims` voxels, from the
/// finest (the grid) to the coarsest: each level `ceil(n / 2)` cells along each axis of the
/// level before it, of `n`, until each axis is at most 8 cells.
pub fn level_dims(dims: [usize; 3]) -> Vec<[usize; 3]> {
    let mut levels = vec![dims];
    while let Some(&last) = levels.last()
        && last.iter().any(|&n| n > COARSEST)
    {
        levels.push(last.map(|n| n.div_ceil(2)));
    }
    levels
}

impl<R: Real> Level<R> {
    /// A level of `dims` cells, every value 0.
    fn zero(dims: [usize; 3]) -> Level<R> {
        let n = dims.iter().product();
        Level {
            dims,
            diag: vec![R::ZERO; n],
            face: std::array::from_fn(|_| vec![R::ZERO; n]),
            x: vec![R::ZERO; n],
            b: vec![R::ZERO; n],
            scratch: vec![R::ZERO; n],
        }
    }

    /// The number of cells.
    fn len(&self) -> usize {
        self.diag.len()
    }

    /// The cells in a layer of constant `k`.
    fn layer(&self) -> usize {
        self.dims[0] * self.dims[1]
    }

    /// The right-hand side and the iterate from `rhs` and `x`, a value per cell.
    ///
    /// Panics if `rhs` or `x` is not a value per cell.
    fn load(&mut self, rhs: &[R], x: &[R]) {
        assert_eq!(
            rhs.len(),
            self.x.len(),
            "the right-hand side is a value per voxel"
        );
        assert_eq!(x.len(), self.x.len(), "the iterate is a value per voxel");
        (self.b.par_chunks_mut(BLOCK), self.x.par_chunks_mut(BLOCK))
            .into_par_iter()
            .zip((rhs.par_chunks(BLOCK), x.par_chunks(BLOCK)))
            .for_each(|((b, xl), (rhs, x))| {
                b.copy_from_slice(rhs);
                xl.copy_from_slice(x);
            });
    }

    /// The sum of the conductances times the iterate of the neighbours of cell `(i, j, k)` at
    /// index `at`, in the order `-x, +x, -y, +y, -z, +z`.
    fn off_diagonal(&self, [i, j, k]: [usize; 3], at: usize) -> R {
        let [nx, ny, nz] = self.dims;
        let stride = [1, nx, nx * ny];
        let ijk = [i, j, k];
        let n = [nx, ny, nz];
        let mut sum = R::ZERO;
        for d in 0..3 {
            if ijk[d] > 0 {
                let below = at - stride[d];
                sum += self.face[d][below] * self.x[below];
            }
            if ijk[d] + 1 < n[d] {
                sum += self.face[d][at] * self.x[at + stride[d]];
            }
        }
        sum
    }

    /// A red-black Gauss-Seidel sweep: the cells of even `i + j + k` then those of odd, or the
    /// reverse with `black_first`.
    fn sweep(&mut self, black_first: bool) {
        let colours = if black_first { [1, 0] } else { [0, 1] };
        for colour in colours {
            self.half_sweep(colour);
        }
    }

    /// The Gauss-Seidel update of the unknown cells of `i + j + k` of parity `colour`.
    fn half_sweep(&mut self, colour: usize) {
        let [nx, ny, _] = self.dims;
        let layer = self.layer();
        let mut fresh = std::mem::take(&mut self.scratch);
        let this = &*self;
        fresh
            .par_chunks_mut(layer)
            .enumerate()
            .for_each(|(k, fresh)| {
                for j in 0..ny {
                    let first = (colour + j + k) % 2;
                    for i in (first..nx).step_by(2) {
                        let at = i + nx * j + layer * k;
                        let diag = this.diag[at];
                        if diag > R::ZERO {
                            fresh[i + nx * j] =
                                (this.b[at] + this.off_diagonal([i, j, k], at)) / diag;
                        }
                    }
                }
            });
        let diag = &self.diag;
        (self.x.par_chunks_mut(layer), fresh.par_chunks(layer))
            .into_par_iter()
            .enumerate()
            .for_each(|(k, (x, fresh))| {
                for j in 0..ny {
                    let first = (colour + j + k) % 2;
                    for i in (first..nx).step_by(2) {
                        if diag[i + nx * j + layer * k] > R::ZERO {
                            x[i + nx * j] = fresh[i + nx * j];
                        }
                    }
                }
            });
        self.scratch = fresh;
    }

    /// The residual `b - A x` into `scratch`, 0 where the cell is no unknown.
    fn residual(&mut self) {
        let [nx, ny, _] = self.dims;
        let layer = self.layer();
        let mut r = std::mem::take(&mut self.scratch);
        let this = &*self;
        r.par_chunks_mut(layer).enumerate().for_each(|(k, r)| {
            for j in 0..ny {
                for i in 0..nx {
                    let at = i + nx * j + layer * k;
                    let diag = this.diag[at];
                    r[i + nx * j] = if diag > R::ZERO {
                        this.b[at] - (diag * this.x[at] - this.off_diagonal([i, j, k], at))
                    } else {
                        R::ZERO
                    };
                }
            }
        });
        self.scratch = r;
    }

    /// The residual in `scratch` summed over the children of each cell of `coarse` into its
    /// right-hand side, a child outside this level 0: the transpose of [`Level::prolong`].
    fn restrict(&self, coarse: &mut Level<R>) {
        let [nx, ny, nz] = self.dims;
        let [cx, cy, _] = coarse.dims;
        let layer = self.layer();
        let r = |i: usize, row: usize| {
            if i < nx {
                self.scratch[row + i]
            } else {
                R::ZERO
            }
        };
        coarse
            .b
            .par_chunks_mut(cx * cy)
            .enumerate()
            .for_each(|(kc, b)| {
                for jc in 0..cy {
                    for ic in 0..cx {
                        let mut sum = R::ZERO;
                        for c in 0..2 {
                            for bb in 0..2 {
                                let (j, k) = (2 * jc + bb, 2 * kc + c);
                                if j < ny && k < nz {
                                    let row = nx * j + layer * k;
                                    sum += r(2 * ic, row) + r(2 * ic + 1, row);
                                }
                            }
                        }
                        b[ic + cx * jc] = sum;
                    }
                }
            });
    }

    /// The iterate of `coarse` added to each of its cells' children that is an unknown.
    fn prolong(&mut self, coarse: &Level<R>) {
        let [nx, ny, _] = self.dims;
        let [cx, cy, _] = coarse.dims;
        let layer = self.layer();
        let diag = &self.diag;
        self.x.par_chunks_mut(layer).enumerate().for_each(|(k, x)| {
            for j in 0..ny {
                for i in 0..nx {
                    if diag[i + nx * j + layer * k] > R::ZERO {
                        x[i + nx * j] += coarse.x[i / 2 + cx * (j / 2 + cy * (k / 2))];
                    }
                }
            }
        });
    }
}

impl<R: Real> Level<R> {
    /// The next coarser level, its faces' conductances half the sum of the fine faces on each
    /// (up to 4), and its diagonal terms outside the faces: the held faces `held` (to held
    /// voxels) as the sum of the children's times `held_scale`, the volume terms `well` (empty
    /// for none) as their sum. Every sum in double of this level's values as `R` holds them,
    /// each result rounded to `R` once: in double the operator's own coarsening, in single that
    /// of a device which holds each level in `float` (`kernels/multigrid.cu`'s `coarsen`).
    fn coarsen(&self, held: &[R], held_scale: f64, well: &[R]) -> (Level<R>, Vec<R>, Vec<R>) {
        let [nx, ny, nz] = self.dims;
        let cdims = self.dims.map(|n| n.div_ceil(2));
        let [cx, cy, _] = cdims;
        let mut coarse = Level::zero(cdims);
        let mut coarse_held = vec![R::ZERO; coarse.len()];
        let mut coarse_well = vec![R::ZERO; if well.is_empty() { 0 } else { coarse.len() }];
        let layer = self.layer();
        let fine = |i: usize, j: usize, k: usize| i + nx * j + layer * k;
        // The value of fine cell (i, j, k), 0 outside the level.
        let value = |values: &[R], i: usize, j: usize, k: usize| {
            if i < nx && j < ny && k < nz {
                values[fine(i, j, k)].wide()
            } else {
                0.0
            }
        };
        let children = |values: &[R], ic: usize, jc: usize, kc: usize| {
            let mut sum = 0.0;
            for c in 0..2 {
                for b in 0..2 {
                    for a in 0..2 {
                        sum += value(values, 2 * ic + a, 2 * jc + b, 2 * kc + c);
                    }
                }
            }
            sum
        };
        if !well.is_empty() {
            coarse_well
                .par_chunks_mut(cx * cy)
                .enumerate()
                .for_each(|(kc, out)| {
                    for jc in 0..cy {
                        for ic in 0..cx {
                            out[ic + cx * jc] = R::of(children(well, ic, jc, kc));
                        }
                    }
                });
        }
        let [c0, c1, c2] = &mut coarse.face;
        (
            c0.par_chunks_mut(cx * cy),
            c1.par_chunks_mut(cx * cy),
            c2.par_chunks_mut(cx * cy),
            coarse_held.par_chunks_mut(cx * cy),
        )
            .into_par_iter()
            .enumerate()
            .for_each(|(kc, (c0, c1, c2, held_c))| {
                for jc in 0..cy {
                    for ic in 0..cx {
                        let (i, j, k) = (2 * ic, 2 * jc, 2 * kc);
                        let at = ic + cx * jc;
                        let mut faces = [0.0; 3];
                        for a in 0..2 {
                            for b in 0..2 {
                                // The 4 fine faces on the coarse cell's upper face along each
                                // axis, between its children of the upper layer and the next
                                // cell's of the lower.
                                faces[0] += value(&self.face[0], i + 1, j + a, k + b);
                                faces[1] += value(&self.face[1], i + a, j + 1, k + b);
                                faces[2] += value(&self.face[2], i + a, j + b, k + 1);
                            }
                        }
                        c0[at] = R::of(0.5 * faces[0]);
                        c1[at] = R::of(0.5 * faces[1]);
                        c2[at] = R::of(0.5 * faces[2]);
                        held_c[at] = R::of(held_scale * children(held, ic, jc, kc));
                    }
                }
            });
        // The diagonal: the faces to the six neighbours plus the restricted terms.
        let cl = cx * cy;
        let face = &coarse.face;
        coarse
            .diag
            .par_chunks_mut(cl)
            .enumerate()
            .for_each(|(kc, diag)| {
                for jc in 0..cy {
                    for ic in 0..cx {
                        let at = ic + cx * jc + cl * kc;
                        let ijk = [ic, jc, kc];
                        let stride = [1, cx, cl];
                        let well = coarse_well.get(at).map_or(0.0, |w| w.wide());
                        let mut sum = coarse_held[at].wide() + well;
                        for d in 0..3 {
                            if ijk[d] > 0 {
                                sum += face[d][at - stride[d]].wide();
                            }
                            sum += face[d][at].wide();
                        }
                        diag[ic + cx * jc] = R::of(sum);
                    }
                }
            });
        (coarse, coarse_held, coarse_well)
    }
}
