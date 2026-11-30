//! Geometric multigrid on the refinement hierarchy of a mesh: `PCMG` with the transport
//! operator discretized again on every level.

use mesh::Mesh;
use parallel::Parallel;
use petsc::{Ksp, Matrix, Vector};

use crate::discretization::Counts;
use crate::{Discretization, PdeError, Result, SharedOperator};

/// The iterations of a smoother, before and after the coarse correction each: a Chebyshev
/// polynomial of degree 2.
const SMOOTHING_STEPS: usize = 2;

/// The interval a Chebyshev smoother targets, from the estimates `emin`, `emax` of the extreme
/// eigenvalues of its Jacobi preconditioned operator (`KSPChebyshevEstEigSet(a, b, c, d)`:
/// `[a emin + b emax, c emin + d emax]`): `[0.1 emax, 1.1 emax]`, the upper part of the
/// spectrum, which the coarser levels cannot represent (PETSc's default transform).
const CHEBYSHEV_TRANSFORM: [f64; 4] = [0.0, 0.1, 0.0, 1.1];

/// The interval of [`CHEBYSHEV_TRANSFORM`] for operators which are not symmetric (advection):
/// `[0.5 emax, 1.2 emax]`. Their Jacobi preconditioned spectrum is complex, where a Chebyshev
/// polynomial of the wider interval grows: with `[0.1 emax, 1.1 emax]` the preconditioned
/// GMRES of a manufactured solution at the cell Peclet number 100 (on the unit square,
/// refinement 2) stagnated beyond 300 iterations. With this interval the solves of the tests
/// of advection took at most 24 iterations (Peclet 100), 8 (a front at Peclet 100) and 6
/// (Peclet below 1), fewer than with `[0.25 emax, 1.1 emax]` or `[0.25 emax, 1.5 emax]`, also
/// for large steps, where diffusion dominates.
const CHEBYSHEV_TRANSFORM_NONSYMMETRIC: [f64; 4] = [0.0, 0.5, 0.0, 1.2];

// The bound of the finest smoother takes the factors of `emax` alone
// ([`FinestSmoother::interval`]): the transforms have none of `emin`.
const _: () = assert!(
    CHEBYSHEV_TRANSFORM[0] == 0.0
        && CHEBYSHEV_TRANSFORM[2] == 0.0
        && CHEBYSHEV_TRANSFORM_NONSYMMETRIC[0] == 0.0
        && CHEBYSHEV_TRANSFORM_NONSYMMETRIC[2] == 0.0
);

/// The equations of the coarsest level of the algebraic multigrid of the coarse solve on several
/// processes, at most, which its coarse solver solves directly (PETSc's default is 50). Fewer
/// levels with a larger direct solve make the coarse solve more exact and cheaper in messages:
/// on the 281 mg/kg slide (21,000 coarse equations, 8 processes, advection) the GMRES iterations
/// of a solve to 1e-10 fell from 19.6 to 15.1, the messages of the solves by 61 % and their flops
/// by 15 %, and the transport phase by 20 %; 1000 and 2000 equations gave 16.6 iterations, 10,000
/// the same as 5000 (`docs/results/2026-11-m4-performance.md`).
const COARSE_EQUATIONS: usize = 5000;

/// The levels of a geometric multigrid preconditioner from [`configure_multigrid`], for keeping
/// them in step with the shift of the operator ([`Multigrid::set_shift`]).
///
/// The preconditioner (PETSc's `PCMG`) holds references to what it needs; this handle shares
/// the operators of the levels and holds their assembled matrices, which it assembles again
/// when the shift changes.
#[derive(Debug)]
pub struct Multigrid {
    /// The operators of the levels, coarse first.
    levels: Vec<SharedOperator>,
    /// The operators of the levels assembled, coarse first.
    assembled: Vec<Matrix>,
    /// The smoother of the finest level, with what [`Multigrid::bound_finest_smoother`] needs;
    /// none for a mesh of one level (the coarse solver alone).
    finest_smoother: Option<FinestSmoother>,
}

/// The smoother of the finest level of a [`Multigrid`] and what its bound needs.
#[derive(Debug)]
struct FinestSmoother {
    smoother: Ksp,
    /// The factors of the bound of [`Multigrid::bound_finest_smoother`] its interval takes, low
    /// and high: those of the estimate in [`CHEBYSHEV_TRANSFORM`] or
    /// [`CHEBYSHEV_TRANSFORM_NONSYMMETRIC`].
    interval: [f64; 2],
    /// The sums of the absolute values of the rows of the operator, a vector of the finest
    /// level.
    rows: Vector,
    /// The absolute values of the diagonal of the assembled finest level, a vector of the finest
    /// level, in step with it ([`Multigrid::set_shift`]).
    diagonal: Vector,
}

impl FinestSmoother {
    /// Takes the diagonal of `assembled`, the finest level assembled again.
    fn update_diagonal(&mut self, assembled: &Matrix) -> Result<()> {
        assembled.diagonal(&mut self.diagonal)?;
        self.diagonal
            .with_array_mut(|d| d.iter_mut().for_each(|d| *d = d.abs()))?;
        Ok(())
    }
}

/// Makes the preconditioner of `ksp` geometric multigrid (`PCMG`, V-cycles) over the levels of
/// `mesh`, with the operators `levels`: one per level of the mesh, coarse first, on the
/// discretizations of [`Discretization::hierarchy`] (each linked to the one before), each with
/// the coefficients of its level (the same coefficient functions at its quadrature points) and
/// the same terms and shift. The operator of `ksp` should be the operator `levels` ends with: as
/// a shell matrix, or assembled, the matrix [`Multigrid::finest`] (or one of its pattern at a
/// shift near the shift of the levels, which the multigrid then preconditions). For a solve on
/// a coarser level `l`, `levels` holds the operators of the levels `0..=l` only. `symmetric` says
/// whether the operators are symmetric positive definite (diffusion and reaction), or not (with
/// advection). Collective.
///
/// - Interpolation: `DMCreateInterpolation` from each level to the next, between the DMs of
///   the discretizations (nested P1 spaces; essential dofs are left out on both levels).
///   Restriction: its transpose.
/// - Coarser levels: the operator discretized again on the level (its [`SharedOperator`]), not
///   the Galerkin product.
/// - Every level works on the operator of the level assembled ([`crate::Transport::assemble`]):
///   the smoothers, the residuals of the levels and the coarse solver apply the assembled
///   matrices, which are several times cheaper to apply than the operators of libCEED, and equal
///   them up to rounding. On the finest level, where the matrix of the preconditioner of `ksp`
///   is the finest assembled one, `PCMG` gives the smoother and the residual the operators of
///   `ksp` instead (its Amat under `PCSetUseAmat`, PETSc's default for `PCMG`): in a
///   [`crate::Problem`] the Jacobian of the Newton iterations, with the derivative of the
///   limiter, which the smoother needs at high Peclet numbers. The Krylov method of `ksp`
///   applies the operator of `ksp`.
/// - Smoothers, on every level but the coarse one: 2 iterations of Chebyshev, preconditioned
///   by Jacobi (the diagonal of the assembled operator), on `[0.1 emax, 1.1 emax]` for the
///   largest eigenvalue `emax` estimated by 10 iterations of CG if `symmetric`, else on
///   `[0.5 emax, 1.2 emax]` estimated by GMRES (`KSPChebyshevEstEigSet`, with the estimator
///   set explicitly). The estimates are renewed when the operator of the level changes. The
///   assembled operators are marked symmetric positive definite if `symmetric`. A caller whose
///   operator of `ksp` changes more often than the levels (the Jacobian of Newton iterations)
///   bounds the interval of the finest smoother instead ([`Multigrid::bound_finest_smoother`]).
/// - Coarse level (level 0), `preonly` on the assembled operator: on one process its LU
///   factorization (`PCLU`, PETSc's own), an exact coarse solve; on several, one application of
///   algebraic multigrid (`PCGAMG`), which runs on any number of processes without external
///   packages, coarsened until a level has at most 5000 equations, which it solves directly,
///   with the operators of its coarser levels summed in a fixed order, so that runs alike give
///   the same bits ([`petsc::set_global_reproducible_ptap`]; a global option of the
///   process, set by the first such multigrid). A mesh of one level is solved this way alone.
///   On the generated lobule (one process, 3,093 coarse vertices, advection, solves to 1e-6) LU
///   took 4.6 GMRES iterations a solve where algebraic multigrid took 7.0, 24 % fewer flops in
///   the solves and 21 to 35 % less time in the transport; on 8 processes a redundant LU of the
///   281 mg/kg slide's 21,000 coarse equations made the transport 2.7 times slower
///   (`docs/results/2026-11-m4-performance.md`).
///
/// The options of the solver override these settings (`KSPSetFromOptions` after this call):
/// under its prefix `<p>`, `-<p>pc_type`, `-<p>mg_levels_ksp_max_it`, `-<p>mg_coarse_pc_type`
/// and the like (`-<p>mg_coarse_` is the coarse solver for a mesh of one level too).
///
/// When the shift changes, [`Multigrid::set_shift`] changes it on every level and assembles the
/// levels again, and the operator of `ksp` must be marked changed ([`Matrix::mark_changed`]; a
/// `TS` does when [`petsc::Implicit::jacobian`] returns true) for the preconditioner to be
/// rebuilt.
///
/// Errors (on every process): [`PdeError::NotHierarchy`] unless `levels` has one operator per
/// level of `mesh` from level 0 up to a level of the mesh, each on the discretization linked to
/// the one before, and the last of the size of the operator of `ksp`, if it has one.
pub fn configure_multigrid(
    ksp: &mut Ksp,
    mesh: &Mesh,
    levels: &[SharedOperator],
    symmetric: bool,
) -> Result<Multigrid> {
    let n = levels.len();
    if n == 0 || n > mesh.levels().len() {
        return Err(PdeError::NotHierarchy(format!(
            "{n} operators for the {} levels of the mesh",
            mesh.levels().len()
        )));
    }
    let discs: Vec<Discretization> = levels
        .iter()
        .map(|op| op.0.borrow().discretization())
        .collect();
    // The coarsest operator on level 0: its DM a clone of the level, with the same cells.
    let cells = |dm: &petsc::Dm| dm.height_stratum(0).map(|cells| cells.end - cells.start);
    let other = cells(discs[0].dm())? != cells(&mesh.levels()[0])?;
    if discs[0].dm().comm().max_int(other.into())? > 0 {
        return Err(PdeError::NotHierarchy(format!(
            "the first of {n} operators is not on level 0 of the mesh"
        )));
    }
    for (level, pair) in discs.windows(2).enumerate() {
        let coarse = pair[1].dm().coarse_dm()?;
        if coarse.is_none_or(|dm| dm.as_raw() != pair[0].dm().as_raw()) {
            return Err(PdeError::NotHierarchy(format!(
                "the discretization of level {level} is not the coarse level of level {} \
                 (Discretization::hierarchy links them)",
                level + 1
            )));
        }
    }
    // The finest operator of the levels is the operator of the solver, as far as the sizes tell.
    if let Some(sizes) = ksp.operator_sizes()? {
        let last = discs[n - 1].shared().global_sizes;
        let other = sizes != last;
        if discs[0].dm().comm().max_int(other.into())? > 0 {
            return Err(PdeError::NotHierarchy(format!(
                "the last of {n} operators (level {}, {} dofs) is not of the size of the operator \
                 of the solver ({} rows)",
                n - 1,
                last.1,
                sizes.1
            )));
        }
    }

    let counts = &discs[n - 1].shared().counts;
    Counts::count(&counts.multigrids);
    let assembled = levels
        .iter()
        .map(|op| {
            let mut matrix = op.0.borrow().assemble()?;
            if symmetric {
                matrix.set_spd()?;
            }
            Ok(matrix)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut pc = ksp.pc()?;
    let prefix = pc.options_prefix()?;
    pc.set_type("mg")?;
    pc.mg_set_levels(n)?;
    let mut finest_smoother = None;
    for level in 1..n {
        let interpolation = discs[level - 1]
            .dm()
            .create_interpolation(discs[level].dm())?;
        pc.mg_set_interpolation(level, &interpolation)?;
        let mut smoother = pc.mg_smoother(level)?;
        smoother.set_type("chebyshev")?;
        smoother.set_pc_type("jacobi")?;
        smoother.set_tolerances(None, None, Some(SMOOTHING_STEPS))?;
        let [a, b, c, d] = if symmetric {
            CHEBYSHEV_TRANSFORM
        } else {
            CHEBYSHEV_TRANSFORM_NONSYMMETRIC
        };
        smoother.chebyshev_est_eig_set(a, b, c, d)?;
        if let Some(mut estimator) = smoother.chebyshev_est_eig_ksp()? {
            estimator.set_type(if symmetric { "cg" } else { "gmres" })?;
        }
        if level < n - 1 {
            // The DMs of the levels: PCMG passes the state of a solver with a DM (a TS) down
            // through them (DMRestrict); without them it would create DMs which cannot.
            smoother.set_dm(discs[level].dm(), false)?;
        }
        // On the finest level too: PCMG keeps them unless the matrix of the preconditioner of
        // `ksp` is this assembled one, where it gives the smoother the operators of `ksp`.
        smoother.set_operators(&assembled[level], &assembled[level])?;
        if level == n - 1 {
            let mut finest = FinestSmoother {
                smoother,
                interval: [b, d],
                rows: discs[level].global_vector()?,
                diagonal: discs[level].global_vector()?,
            };
            finest.update_diagonal(&assembled[level])?;
            finest_smoother = Some(finest);
        }
    }

    let mut coarse_solve = pc.mg_smoother(0)?;
    if n > 1 {
        coarse_solve.set_dm(discs[0].dm(), false)?;
    }
    if n == 1 {
        // PCMG names a single level `mg_levels_0_`: the coarse solver all the same.
        coarse_solve.set_options_prefix(&format!("{prefix}mg_coarse_"))?;
    }
    coarse_solve.set_operators(&assembled[0], &assembled[0])?;
    coarse_solve.set_type("preonly")?;
    let mut coarse_pc = coarse_solve.pc()?;
    if discs[0].dm().comm().size() == 1 {
        coarse_pc.set_type("lu")?;
    } else {
        coarse_pc.set_type("gamg")?;
        coarse_pc.gamg_set_coarse_eq_limit(COARSE_EQUATIONS)?;
        petsc::set_global_reproducible_ptap(discs[0].dm().comm())?;
    }
    Ok(Multigrid {
        levels: levels.to_vec(),
        assembled,
        finest_smoother,
    })
}

impl Multigrid {
    /// The operator of the finest level assembled, in step with the shift
    /// ([`Multigrid::set_shift`]): the matrix of the preconditioner of the solver, which its
    /// Krylov method may apply too, or (with [`petsc::Matrix::duplicate`]) the pattern of the
    /// operator the Krylov method applies.
    pub fn finest(&self) -> &Matrix {
        self.assembled.last().expect("a multigrid has a level")
    }

    /// The operators of the levels assembled, coarse first: the matrices of the smoothers, of
    /// the residuals of the levels and of the coarse solve.
    pub fn assembled(&self) -> &[Matrix] {
        &self.assembled
    }

    /// Makes the multiply of the assembled levels run on the threads of `parallel`
    /// ([`Matrix::set_mult`]): of their smoothers and residuals, and of the coarse solve where
    /// it multiplies (the algebraic multigrid of several processes, whose own levels stay
    /// PETSc's). The results stay those of PETSc's multiply, bit for bit. Through
    /// [`Multigrid::set_shift`] too, which sets their values only.
    pub fn set_mult(&mut self, parallel: &Parallel) -> Result<()> {
        for matrix in &mut self.assembled {
            matrix.set_mult(parallel)?;
        }
        Ok(())
    }

    /// Makes the vectors PETSc creates from the assembled levels (`MatCreateVecs`) run their
    /// operations on the threads of `parallel` ([`crate::install_matrix_vec_ops`]).
    pub fn install_vec_ops(&mut self, parallel: &Parallel) -> Result<()> {
        for matrix in &mut self.assembled {
            crate::install_matrix_vec_ops(matrix, parallel)?;
        }
        Ok(())
    }

    /// Sets the interval of the Chebyshev smoother of the finest level from a bound of the
    /// spectrum of its Jacobi preconditioned operator, where it would estimate it: for the
    /// operator `operator` of the solver, which `PCMG` gives that smoother (see
    /// [`configure_multigrid`]), preconditioned by the diagonal `d` of the finest assembled level,
    /// the Gershgorin bound `g = max_i sum_j |a_ij| / |d_i|` of the real parts of its
    /// eigenvalues, and the interval `[0.1 g, 1.1 g]` if the levels are symmetric, else
    /// `[0.5 g, 1.2 g]` (the factors of the estimate). For an operator which changes at every
    /// Newton iteration, where PETSc would estimate the eigenvalues again at the next linear
    /// solve (10 iterations of GMRES, a fifth of the transport in
    /// `docs/results/2026-11-parallel.md`): one pass over the matrix and one reduction. Call it
    /// after each change of `operator`, as long as it is the operator of the solver. Nothing for
    /// a mesh of one level, or a smoother the options made other than Chebyshev with Jacobi; the
    /// options `-<p>mg_levels_ksp_chebyshev_eigenvalues` and `-<p>mg_levels_ksp_chebyshev_esteig`
    /// of the finest level are replaced by the bound. Collective.
    ///
    /// Errors (on every process): [`PdeError::ZeroDiagonal`] if the diagonal of the finest
    /// assembled level has a zero, where the bound has no value (Jacobi would take 1 there).
    pub fn bound_finest_smoother(&mut self, operator: &Matrix) -> Result<()> {
        let Some(finest) = &mut self.finest_smoother else {
            return Ok(());
        };
        if finest.smoother.type_name()? != "chebyshev"
            || finest.smoother.pc()?.type_name()? != "jacobi"
        {
            return Ok(());
        }
        operator.row_sums_abs(&mut finest.rows)?;
        // A zero of the diagonal makes the bound of this process infinite, and so the reduced
        // one of every process.
        let local = finest.rows.with_array(|rows| {
            finest.diagonal.with_array(|diagonal| {
                rows.iter().zip(diagonal).fold(0.0_f64, |g, (r, &d)| {
                    g.max(if d == 0.0 { f64::INFINITY } else { r / d })
                })
            })
        })??;
        let disc = self
            .levels
            .last()
            .expect("a multigrid has a level")
            .0
            .borrow()
            .discretization();
        let bound = disc.dm().comm().max_real(local)?;
        if bound == f64::INFINITY {
            return Err(PdeError::ZeroDiagonal);
        }
        let [low, high] = finest.interval;
        finest
            .smoother
            .chebyshev_set_eigenvalues(low * bound, high * bound)?;
        Ok(())
    }

    /// Sets the shift of the operators of every level (see [`crate::Transport`]) and assembles
    /// them again (their values; the patterns stay). The coefficients of the levels stay as they
    /// are. The smoothers and the coarse solver are set up again when the preconditioner is
    /// rebuilt next, which the caller triggers by marking the operator of the solver changed
    /// (see [`configure_multigrid`]). Collective.
    pub fn set_shift(&mut self, shift: f64) -> Result<()> {
        for (op, matrix) in self.levels.iter().zip(&mut self.assembled) {
            let mut op = op.0.borrow_mut();
            op.shift = shift;
            op.reassemble(matrix)?;
        }
        if let Some(finest) = &mut self.finest_smoother {
            finest.update_diagonal(self.assembled.last().expect("a multigrid has a level"))?;
        }
        Ok(())
    }
}
