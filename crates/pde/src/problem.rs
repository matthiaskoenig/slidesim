//! One field stepped in time: BDF2 of PETSc's `TS` on the P1 discretization of the finest mesh
//! level, with the coefficients of the field at the quadrature points, and advection by the
//! velocity of a [`Flow`], by algebraic flux correction ([`crate::afc`]).

use std::cell::{OnceCell, RefCell};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use ceed::Ceed;
use contracts::{Coefficient, Condition, FieldSpec, SolverOptions, TimeSpec};
use maps::Maps;
use mesh::Mesh;
use parallel::Parallel;
use petsc::{
    AsVec, Dm, ExactFinalTime, Implicit, InsertMode, Matrix, OptionsScope, Point, ProblemType, Ts,
    VecMut, VecRef, Vector, sys,
};

use crate::afc::{Correction, Edges, Limiter, device::ConvexDevice};
use crate::balance::{Balance, BoundaryEntries, Setup, State};
use crate::exchange::Cells;
use crate::integral::Integral;
use crate::operators::PointValues;
use crate::{
    BoundaryInflow, Discretization, Exchange, Flow, MassBalance, Multigrid, PdeError, PointData,
    Result, SharedOperator, SourceField, Terms, Transport, coefficient_values, configure_multigrid,
    install_matrix_vec_ops, install_vec_ops,
};

/// The options every problem sets before those of the caller, who may override them: the linear
/// solve of a Newton iteration fails after 1000 iterations (PETSc's default is 10,000, which a
/// solve that stagnates spends before the step is taken again), and a time step which fails is
/// not an error inside PETSc (its default for `TS`). An error inside PETSc leaves the solvers in
/// a state from which they cannot step again; without one, the steps read the converged reasons,
/// take a step whose nonlinear solve did not converge again with backward Euler and in shorter
/// steps, and return [`PdeError::Diverged`] where that fails too (see [`Problem::step_to`]).
/// With `-ksp_error_if_not_converged`, `-snes_error_if_not_converged` or
/// `-ts_error_if_step_fails` in the options a solve which does not converge is an error at once.
const SOLVER_LIMITS: &str = "-ksp_max_it 1000 -ts_error_if_step_fails false";

/// The option which sets the largest Courant number of the upwinding of a step (the step times
/// [`Problem::upwind_rate`]): a step of `TimeSpec::dt` beyond it is taken in as many equal
/// steps as bring it below (see [`Problem::step_to`]). Not set by default: steps of `dt`. With
/// fronts where advection dominates, 2 (measured: BDF2 converged up to 2.8) makes the steps
/// independent of the number of processes.
const COURANT_LIMIT_OPTION: &str = "-afc_courant_limit";

/// The window of iterations over which the Newton iterations of a step must reduce the norm of
/// their residual by [`STAGNATION_REDUCTION`], or end as stagnating
/// ([`petsc::Snes::set_guarded_convergence_test`]).
const STAGNATION_WINDOW: usize = 10;

/// See [`STAGNATION_WINDOW`].
const STAGNATION_REDUCTION: f64 = 0.9;

/// The halvings of a step whose nonlinear solve did not converge, at most: the step is taken
/// again in up to `2^MAX_HALVINGS` steps of backward Euler (see [`Problem::step_to`]).
const MAX_HALVINGS: u32 = 8;

/// The initial guess of each step is the solution of the step before, not PETSc's default, its
/// extrapolation from the steps before. The steps are far longer than the time in which the
/// field relaxes after a change of its sources (the exchange with the cells, the boundary
/// values), and extrapolation carries the relaxation on past its end: a worse guess, and since
/// the linear solve reduces the residual of the guess by the tolerance, a worse solution. On the
/// generated lobule with cells at a linear tolerance of 1e-6, the fields differed from those of
/// 1e-12 by 4e-7 with extrapolation and by 6e-8 without, at the same Krylov iterations; on the
/// 281 mg/kg slide 7 % fewer iterations (`docs/results/2026-11-m4-performance.md`).
const PREVIOUS_SOLUTION_AS_GUESS: &str = "-ts_bdf_initial_guess_extrapolate 0";

/// The linear solves of the Newton iterations of a step to the tolerance of Eisenstat and Walker,
/// which follows the reduction of the nonlinear residual, instead of each to the tolerance of the
/// step: on the toy lobule (`testdata/studies/lobule_toy`, 21 steps at the Courant number about
/// 6) the steps took 97 Newton iterations of 210 Krylov iterations in all (SUPG, linear: 21
/// solves of 155).
const NONLINEAR_ITERATIONS: &str = "-snes_ksp_ew";

/// The unit of concentrations (of the contracts): the name of the component of the field, for
/// viewers.
const CONCENTRATION_UNIT: &str = "mM";

/// A change of the shift of the Jacobian, relative to the shift, beyond which its matrix is
/// assembled again (and without multigrid, its preconditioner rebuilt). Smaller changes are
/// rounding (BDF2 with a fixed step computes shifts which differ in the last bits).
const SHIFT_TOLERANCE: f64 = 1e-12;

/// The factor by which the shift of the Jacobian may differ from the shift the multigrid
/// preconditioner was built at, either way, for a Jacobian whose shift the step before did not
/// have: the preconditioner is kept for it. The multigrid of the shift `s_b` preconditions the
/// Jacobian of `s` nearly as well while `s / s_b` is within a factor of 2 (for symmetric
/// operators the eigenvalues of `J(s_b)^-1 J(s)` lie between 1 and `s / s_b`). The factor spans
/// the three shifts of a start of BDF2 with the step `dt` (`2 / dt` for the half step, `3 / dt`,
/// then `1.5 / dt`), so that a restart of the time integration ([`Problem::modify`]) builds no
/// preconditioner, and adaptive steps, whose shift changes at most steps, build one only when
/// the step drifted by a factor of 2. A shift which two Jacobians in a row have (fixed steps)
/// gets its own preconditioner. The factor 2 lies exactly between `3 / dt` and `1.5 / dt`, so
/// the range is wider by [`PRECONDITIONER_ROUNDING`].
const PRECONDITIONER_RANGE: f64 = 2.0;

/// How much wider than [`PRECONDITIONER_RANGE`], relatively, the range of the shifts is in which
/// the preconditioner is kept: the shifts of `TSBDF` are computed from the times of its steps
/// (`1 / (t - t1) + 1 / (t - t2)`), whose differences carry the rounding of the times (at
/// `t` = 1.3 s and `dt` = 0.1 s, 3/dt and 1.5/dt are a factor of 2 apart up to a few 1e-16
/// either way, beyond 2 in 12 of 20 restarts), and a restart should build no preconditioner
/// whatever the times. Far above the rounding of the times of a run (1e-16 relative to the
/// step for times up to about 1e6 steps), far below any change of the step.
const PRECONDITIONER_ROUNDING: f64 = 1e-8;

/// The factor by which the diagonal terms of the Jacobian (see [`Equation::diagonal_ratios`]) may
/// differ from those the multigrid was built with, either way, at an unchanged shift, for the
/// preconditioner to be kept when only the sink of the element terms changed: the sink changes at
/// every split step and pass of the coupling of the cells, mostly by a little, and a rebuild
/// costs the assembly of every level and the setup of the smoothers and the coarse solver. On the
/// unit square (refinement 2, `kappa dt` 5, `small_sink_changes_keep_the_multigrid`), the split
/// step after a change of the sink by 10 % took 133 Krylov iterations with the preconditioner of
/// the sink before, and 134 with one rebuilt for it.
const SINK_RANGE: f64 = 1.25;

/// The net flow through a tag, relative to the largest net flow through a tag, above which the
/// tag has inflow ([`PdeError::Inflow`]).
const INFLOW_THRESHOLD: f64 = 1e-10;

/// The builds of the multigrid preconditioner at a new shift of a [`Problem`] by their reason
/// ([`Problem::preconditioner_builds_by_reason`]), at the first Newton iteration of a stage. Each
/// build has one reason, the first that applies in this order:
/// - `initial`: the first build (the multigrid is configured at shift 0);
/// - `out_of_range`: the diagonal of the Jacobian (the shift times the lumped mass, plus the sink
///   of the element terms) left the factor 2 (`PRECONDITIONER_RANGE`) either way around the one
///   the preconditioner was built for;
/// - `repeated_shift`: two stages in a row have a shift other than the one it was built at (the
///   shift of BDF2 after the first step of backward Euler);
/// - `sink`: two stages in a row have a sink of the element terms other than the one it was
///   built with, which moved the diagonal of the Jacobian beyond the factor 1.25 (`SINK_RANGE`).
///
/// A [`Problem::restore`] which puts the multigrid of its checkpoint back is not a build.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct BuildReasons {
    pub initial: u64,
    pub out_of_range: u64,
    pub repeated_shift: u64,
    pub sink: u64,
}

impl BuildReasons {
    /// The builds of every reason.
    pub fn total(&self) -> u64 {
        self.initial + self.out_of_range + self.repeated_shift + self.sink
    }
}

/// The state of a [`Problem`] at a time, to go back to ([`Problem::checkpoint`],
/// [`Problem::restore`]).
#[derive(Debug)]
pub struct Checkpoint {
    /// The problem's number ([`Problem::checkpoint`]).
    serial: u64,
    u: Vector,
    t: f64,
    dt: f64,
    /// Whether the time integration started afresh at the checkpoint.
    exact: bool,
    integral: Integral,
    mark: Mark,
    carried: Vec<f64>,
    carried_t: f64,
    f: Vec<f64>,
    terms: Option<ElementTerms>,
    sink: Option<Rc<Sink>>,
    release: Option<Rc<Vector>>,
    built_shift: f64,
    built_sink: Option<Rc<Sink>>,
    stage_before: Option<(f64, u64)>,
}

impl Checkpoint {
    /// The time of the checkpoint (s).
    pub fn time(&self) -> f64 {
        self.t
    }

    /// Whether the time integration starts afresh at the checkpoint, so that the steps after a
    /// restore are those after it, bit for bit (see [`Problem::checkpoint`]).
    pub fn exact(&self) -> bool {
        self.exact
    }
}

/// What a [`Problem`] takes besides its field: the maps its coefficient tables refer to, and
/// the flow which carries a field with advection.
#[derive(Debug, Clone, Copy)]
pub struct Inputs<'a> {
    /// The maps, read for the cells of this process (see [`mesh::Mesh::local_bounds`]).
    pub maps: &'a Maps,
    /// The Darcy flow of the study on the same mesh, for fields with advection (others ignore
    /// it).
    pub flow: Option<&'a Flow>,
}

/// What a change of the solution between steps ([`Problem::modify`]) exchanged with what is
/// outside the field, for the mass balance over an interval ([`Problem::interval_balance`]):
/// amounts in mM*um^2, positive into the field. The change of `int phi u`
/// ([`Problem::total_mass`]) is `exchange` plus the sum of `resupply`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Exchanged {
    /// What cell models gave to the field ([`MassBalance::exchange`]).
    pub exchange: f64,
    /// What the Dirichlet values of each tag resupplied ([`BoundaryInflow::resupply`]).
    pub resupply: Vec<(String, f64)>,
}

/// The field `u` of a [`FieldSpec`] on a [`Mesh`], stepped in time:
///
/// `phi u_t + w . grad u = div(phi d grad u) - phi k u + phi f`, with `phi` the porosity
/// (dimensionless), `w` the Darcy velocity of the flow (um/s) if the field has advection (else
/// zero), `d` the diffusion coefficient (um^2/s), `k` the decay rate (1/s) and `f` the source
/// (mM/s), on the finest level of the mesh (triangles in 2D, tetrahedra in 3D), in the weak form
/// of P1 elements:
///
/// `M_phi u_t + (A_w + K_(phi d) + M_(phi k)) u = int phi f v + sum_i int_(Gamma_i) q_i v`,
///
/// `M_c` the mass matrix weighted with `c`, `A_w` advection (`int (w . grad u) v`) and `K_c` the
/// stiffness matrix of `c`, discretized by algebraic flux correction (`crate::afc`): the
/// low-order operator `M_L u_t + (A_w + K_(phi d) + D + R_L) u` (the lumped mass `M_L` of `phi`,
/// the lumped reaction `R_L` of `phi k`, the artificial diffusion `D` of discrete upwinding on
/// the edges of the mesh, an M-matrix), and the antidiffusive fluxes which make it the Galerkin
/// form again, limited by monolithic convex limiting so that each node stays within bounds from
/// the values of its neighbours at the start of the step and their prediction (fixed over the
/// step): with backward Euler no value leaves them and none becomes negative; the same scheme
/// with and without advection (`docs/methods/transport.md`). The velocity of a flow is its
/// conservative velocity, with `div w = 0` in each cell and a continuous normal component
/// (Darcy without sources), so the advective form equals the conservative one. The coefficients
/// are numbers or tables over maps ([`Coefficient`]), evaluated at the quadrature points of every
/// level of the mesh ([`coefficient_values`]), with the velocity of the flow on that level
/// ([`Flow::velocity`], solved on every level): the coarser levels of the multigrid
/// preconditioner discretize the same equation again (their low-order operators).
///
/// Boundary conditions, by tag ([`FieldSpec::boundaries`]): a Dirichlet value is fixed on the
/// tag (an essential boundary; where tags meet, the value of the tag listed last holds); a flux
/// `q` is an inward diffusive flux (`phi d grad u . n`) on the boundary edges of the tag
/// (mM*um/s); everywhere else the diffusive flux is zero (the natural boundary condition). With
/// advection, every tag through which the flow enters the domain (positive [`Flow::tag_flows`])
/// needs a Dirichlet condition ([`PdeError::Inflow`] otherwise); where the flow leaves, without
/// a condition, the outflow is free: the advective form needs no boundary term, and the
/// diffusive flux is zero. The flow may come back in locally through a tag of net outflow (the
/// conservative velocity has no normal component on walls without flow); on each facet of the
/// boundary without Dirichlet condition where `w . n < 0` (a negative outward flux), the term
/// `int (w . n)^- u v` (`(w . n)^- = max(0, -w . n)`) keeps the advective flux from entering
/// ([`PointData::with_backflow`], with the flux through the facet, [`Flow::boundary_fluxes`]), in
/// the residual, the Jacobian and the operators of every multigrid level.
///
/// Conservation: [`Problem::total_mass`] is the amount of substance `int phi u`, and
/// [`Problem::mass_balance`] its balance at the end of a step from the discrete equations (the
/// consistent fluxes at the Dirichlet tags, the advective outflow at the others, and the
/// advection defect, zero to rounding for the conservative velocity, see [`MassBalance`]).
/// [`Problem::interval_balance`] is the balance over the steps since a time
/// ([`Problem::start_interval`]), the changes of [`Problem::modify`] included, each term its
/// mean rate: the terms integrated by the weights of the BDF steps (`Integral`), so that they
/// add up to the change of the amount exactly (up to the residuals of the solves).
///
/// Time integration: `TSBDF` of order 2 with the time step [`TimeSpec::dt`]: fixed, or the initial
/// step of `TSAdapt` `basic` if [`TimeSpec::adaptive`], one step at a time, each checked for values
/// below zero (with a fallback to backward Euler, see [`Problem::step_to`]). The limiter makes the
/// equations of a step nonlinear (piecewise linear): Newton's method (`SNESNEWTONLS`, PETSc's
/// backtracking line search) with the exact derivative of the limited fluxes, which with the bounds
/// fixed over the step depend on the values of their own edge only (the Galerkin Jacobian where no
/// flux is limited, where the step is one Newton iteration), to the relative tolerance
/// [`SolverOptions::linear_rtol`], for the norm of the residual against that of the initial guess
/// and for the norm of the Newton step against that of the solution (on the toy lobule 4 to 6
/// iterations a step). Each Newton iteration is one linear solve, to the tolerance of Eisenstat and
/// Walker (looser while the nonlinear residual is far from converged): GMRES, with advection and
/// without (the Jacobian is not symmetric where a flux is limited), preconditioned by geometric
/// multigrid over the levels of the mesh ([`configure_multigrid`]), with the low-order operator of
/// every level (an M-matrix: robust smoothing however strong the advection; a mesh without
/// refinements is solved by its coarse solver, algebraic multigrid, alone). The operators of
/// libCEED ([`Transport::low_order`]) are built once and assembled into sparse matrices, which the
/// steps apply: an assembled matrix is several times cheaper to apply than its operator, and equals
/// it up to rounding. The residual applies the assembled low-order steady terms and lumped mass,
/// with the steady terms of the Dirichlet values computed once, the limited fluxes, and the source
/// integrated when it changed ([`Problem::source_mut`]). The Jacobian is assembled at each Newton
/// iteration in the pattern of the finest level of the multigrid ([`Multigrid::finest`]); the
/// multigrid preconditioner stays as it was built while the shift is within a factor of 2 of its
/// shift, and is built again at the new shift beyond, and at a shift two steps in a row have (the
/// operators of the levels assembled again, the smoothers and the coarse solver set up again). The
/// smoother of the finest level applies the Jacobian of the Newton iterations, the operator of the
/// Krylov method, which `PCMG` gives it; the interval of that Chebyshev smoother is the Gershgorin
/// bound of the Jacobian at each Newton iteration ([`Multigrid::bound_finest_smoother`]), where
/// PETSc would estimate it again at every linear solve. The operators, their matrices and the
/// multigrid are kept from step to step and from one [`Problem::step_to`] to the next.
///
/// PETSc options: the `TS` and its solvers have the options prefix `<field id>_` (`u_` for the
/// field `u`, so its linear solver reads `-u_ksp_type`). Their options, lowest precedence first:
/// 1. the defaults of the problem: `-ksp_max_it 1000 -ts_error_if_step_fails false` (see
///    [`Problem::step_to`]), `-ts_bdf_initial_guess_extrapolate 0` (the solution of the step
///    before as the initial guess of a step), `-snes_ksp_ew` (the linear solves of the Newton
///    iterations to the tolerance of Eisenstat and Walker), and `-ksp_rtol` of
///    [`SolverOptions::linear_rtol`] (the residual of the nonlinear solve of each step reduced
///    by it; 1e-10 by default);
/// 2. the options of the caller ([`SolverOptions::petsc_options`] of [`Problem::new`], for
///    example `solver.petsc_options` of a study), written without the prefix;
/// 3. options under the prefix already in the global options database, from the command line
///    (or set by the caller of PETSc), for example `-u_ksp_rtol 1e-6`.
///
/// The problem sets the options of 1 and 2 which are not in the database already under the prefix
/// while it lives ([`OptionsScope`]), and removes them when dropped; it leaves those of 3 as they
/// are. The tolerances of the nonlinear solve follow the relative tolerance of the linear solves
/// the options leave (`-snes_rtol` and `-snes_stol` default to it; options which set them win).
/// The options override the
/// multigrid preconditioner too: for example `-pc_type jacobi` replaces it,
/// `-mg_levels_ksp_max_it 3` changes its smoothers and `-mg_coarse_pc_type gamg` its coarse solver
/// (algebraic multigrid on one process too). Options which change the time integration are
/// followed; `-ts_bdf_order 1` keeps [`Problem::interval_balance`] and [`Problem::time_means`],
/// which follow the steps of BDF of order 1 and 2, and a time integration they cannot follow
/// (`-ts_type cn`, `-ts_bdf_order 3`) gives neither ([`Problem::without_interval_balance`] says
/// why). [`Problem::unused_options`] names the options of `solver.petsc_options` which no solver
/// of this field read, for the caller which holds every field of a study to end the run over, so
/// a study is never measured without a setting it asks for.
///
/// Processes: the limiter takes the bounds of every node from its neighbours on every process, and
/// each edge's flux is computed once, by the process which owns the edge, so the discrete equations
/// do not depend on the partition. The solution depends on the number of processes up to the
/// tolerance of the solves, since the preconditioner does (algebraic multigrid aggregates the
/// coarse level by partition, and the eigenvalue estimates of the smoothers start from a vector of
/// the global numbering of the dofs, which follows the partition). With the default
/// [`SolverOptions::linear_rtol`] of `1e-10`, runs on different numbers of processes agree to about
/// the tolerance (integrals of the solution within `1e-11` relative on `tissue_small`), where
/// PETSc's default (`1e-5`) would not; a looser tolerance loosens this too.
///
/// Units: the amounts here are in mM*um^2 in 2D and in mM*um^3 in 3D, the measure of the mesh
/// ([`crate::measure_unit`]); where the documentation names mM*um^2, it is that of 2D.
///
/// Limit: one problem per field id lives at a time in a process, since it owns the options under
/// its prefix; [`Problem::new`] fails for a second one until the first is dropped. Field ids
/// match `^[A-Za-z][A-Za-z0-9_]*$` (the contracts enforce it; [`Problem::new`] checks it again).
#[derive(Debug)]
pub struct Problem {
    ts: Ts<Equation>,
    /// The solution: a global vector, without the essential dofs.
    u: Vector,
    /// The time of `u`, in s.
    t: f64,
    /// The size of the next step: fixed, or the latest choice of the adaptor.
    dt: f64,
    adaptive: bool,
    /// Why the time integration failed, if it did: then the problem does not step again.
    failure: Option<String>,
    disc: Discretization,
    /// The finest level without essential boundaries, for the mass balance.
    free: Discretization,
    dirichlet: Vec<(String, f64)>,
    fluxes: Vec<(String, f64)>,
    /// The tags of the conditions of the field, in the order listed.
    conditions: Vec<String>,
    /// The tags of facets of the mesh, in its order.
    facet_tags: Vec<String>,
    /// The flux out of the domain through each facet of the boundary of the finest level, sorted
    /// by facet (none without advection).
    boundary_fluxes: Vec<(Point, f64)>,
    values: PointValues,
    /// The operators of the mass balance, built at its first computation.
    balance: OnceCell<Balance>,
    /// The start of the interval of [`Problem::interval_balance`].
    mark: Mark,
    /// Why there is no [`Problem::interval_balance`]: the options chose a time integration other
    /// than `TSBDF` of order 2.
    without_interval_balance: Option<String>,
    /// The discretizations of the levels, coarse first, for tests of the reuse of operators.
    levels: Vec<Discretization>,
    /// The operators of the levels of the multigrid, coarse first: the finest is the Jacobian.
    level_operators: Vec<SharedOperator>,
    /// Of each level but the finest: the coarse element (local cell of level 0) of each local
    /// cell, and the integral of values at its quadrature points, for the sink of the element
    /// terms there (built at the first [`Problem::set_element_terms`]).
    coarse_of: Vec<Vec<usize>>,
    sink_sources: Vec<SourceField>,
    /// The field id.
    id: String,
    /// The number of the problem in the process, for its checkpoints.
    serial: u64,
    /// The solution at the start of the step being taken, for the positivity fallback.
    start: Vector,
    /// The BDF order of the time integration if a step can fall back to backward Euler (`TSBDF`
    /// of an order above one), else `None`.
    fallback_order: Option<usize>,
    /// The number of steps taken again with backward Euler.
    fallbacks: u64,
    /// The number of steps whose nonlinear solve failed and which were taken again (see
    /// [`Problem::step_to`]), and of those taken again in shorter steps (each attempt).
    recovered: u64,
    shortened: u64,
    /// The number of times the time integration started afresh (see [`Problem::restarts`]).
    restarts: u64,
    /// [`Problem::upwind_rate`], and the largest Courant number of the upwinding of a step (see
    /// [`COURANT_LIMIT_OPTION`]; infinite if not set).
    upwind_rate: f64,
    courant_limit: f64,
    /// The amount the positivity of the solution added in all (mM*um^2).
    clamped: f64,
    /// The largest absolute Dirichlet value.
    dirichlet_max: f64,
    /// The rates of the element terms (see [`Cells::rates`]) integrated by the steps at the last
    /// [`Problem::start_carried`].
    carried_mark: Vec<f64>,
    /// The time of the last [`Problem::start_carried`] (s), the start of [`Problem::time_means`].
    carried_t: f64,
    /// The options of the caller (`SolverSpec::petsc_options`), which
    /// [`Problem::unused_options`] reports the unread ones of.
    petsc_options: String,
    /// Dropped after the `TS`, which may read options until it is destroyed.
    options: OptionsScope,
}

/// The numbers of the problems of the process ([`Problem::checkpoint`]).
static SERIALS: AtomicU64 = AtomicU64::new(0);

impl Problem {
    /// The problem of the field `field` on the finest level of `mesh`, at t = 0 with the uniform
    /// initial value `field.initial` and the source `field.source`, with its coefficients from
    /// the maps of `inputs` and, with advection, the velocity of the flow of `inputs` (solved on
    /// `mesh`), stepped as `time` says (its time step and adaptivity), on the backend of `ceed`
    /// and the threads of `parallel` (the limiter, the multiply, the operations of the vectors),
    /// with the tolerance of the linear solves `solver.linear_rtol` and the PETSc options
    /// `solver.petsc_options` (for example `-ksp_type bcgs`), which override the defaults of the
    /// problem (`-ksp_rtol` included) and give way to options under the prefix already in the
    /// database (see [`Problem`]). Collective.
    ///
    /// Errors: [`PdeError::Unsupported`] if the field id cannot be an options prefix (it starts
    /// with an ASCII letter and has ASCII letters, digits and `_` only), a flux is on a tag
    /// which is not of boundary edges, or the field has advection without a flow (or with the
    /// flow of another mesh); [`PdeError::Inflow`] if the field has advection and a tag with
    /// inflow has no Dirichlet condition; [`PdeError::Mesh`] for a tag the mesh does not have;
    /// [`PdeError::Map`] (on every process) if a coefficient table cannot be evaluated at a
    /// quadrature point of a level, naming the field and the coefficient; [`PdeError::Petsc`]
    /// if a problem of the same field id is alive, or PETSc rejects the options.
    pub fn new(
        mesh: &Mesh,
        field: &FieldSpec,
        time: &TimeSpec,
        ceed: &Ceed,
        parallel: &Parallel,
        solver: &SolverOptions,
        inputs: &Inputs,
    ) -> Result<Problem> {
        let prefix = options_prefix(&field.id)?;
        let flow = match (field.advection, inputs.flow) {
            (false, _) => None,
            (true, Some(flow)) => Some(flow),
            (true, None) => {
                return Err(PdeError::Unsupported(format!(
                    "advection of field '{}' without a flow (a perfusion)",
                    field.id
                )));
            }
        };
        let tolerance = format!("-ksp_rtol {:e}", solver.linear_rtol);
        let options = OptionsScope::new(
            &prefix,
            &[
                SOLVER_LIMITS,
                PREVIOUS_SOLUTION_AS_GUESS,
                NONLINEAR_ITERATIONS,
                tolerance.as_str(),
                solver.petsc_options.as_str(),
            ],
        )?;

        let dim = mesh.finest().dimension()?;
        let mut dirichlet = Vec::new();
        let mut fluxes = Vec::new();
        for boundary in &field.boundaries {
            let tag = mesh.tag(&boundary.tag)?;
            match boundary.condition {
                Condition::Dirichlet { value } => dirichlet.push((tag.name, value)),
                Condition::Flux { value } => {
                    if usize::from(tag.dim) + 1 != dim {
                        return Err(PdeError::Unsupported(format!(
                            "a flux on tag '{}' of dimension {}: fluxes are on boundary edges \
                             (dimension {})",
                            tag.name,
                            tag.dim,
                            dim - 1
                        )));
                    }
                    fluxes.push((tag.name, value));
                }
            }
        }
        // Before the first step: the flow enters only where the field is fixed. The flows are the
        // same on every process.
        if let Some(flow) = flow {
            let fixed: Vec<&str> = dirichlet.iter().map(|(t, _)| t.as_str()).collect();
            if let Some(tag) = inflow_without_dirichlet(flow.tag_flows(), &fixed) {
                return Err(PdeError::Inflow {
                    tag: tag.to_string(),
                    field: field.id.clone(),
                });
            }
        }
        let conditions = field
            .boundaries
            .iter()
            .map(|b| Ok(mesh.tag(&b.tag)?.name))
            .collect::<Result<Vec<_>>>()?;
        let facet_tags = mesh
            .tags()
            .iter()
            .filter(|tag| usize::from(tag.dim) + 1 == dim)
            .map(|tag| tag.name.clone())
            .collect();
        let essential: Vec<&str> = dirichlet.iter().map(|(tag, _)| tag.as_str()).collect();
        let levels = Discretization::hierarchy(mesh, ceed, 1, &essential)?;
        let finest = levels.len() - 1;
        let disc = levels.last().expect("a mesh has a level").clone();
        // For viewers of the solution (see `Problem::local_solution`); the clone is a handle of
        // the same DM.
        disc.dm()
            .clone()
            .set_field_names(0, &field.id, &[CONCENTRATION_UNIT])?;

        let load = if fluxes.is_empty() {
            None
        } else {
            let fluxes: Vec<(&str, f64)> = fluxes.iter().map(|(t, q)| (t.as_str(), *q)).collect();
            Some(disc.boundary_load(&fluxes)?)
        };
        // The velocity of the flow on each level, with advection.
        let velocity = |level: usize, disc: &Discretization| -> Result<Option<Advection<'_>>> {
            let Some(flow) = flow else {
                return Ok(None);
            };
            let other = flow.levels() != mesh.levels().len()
                || flow.velocity(level).len() != disc.num_quadrature_points();
            if disc.dm().comm().max_int(other.into())? > 0 {
                return Err(PdeError::Unsupported(format!(
                    "advection of field '{}' by a flow of another mesh (velocities for other \
                     quadrature points)",
                    field.id
                )));
            }
            Ok(Some(Advection {
                velocity: flow.velocity(level),
                boundary_fluxes: flow.boundary_fluxes(level),
                dirichlet: &essential,
            }))
        };
        // The coefficients of the finest level first: a map error names a point of the level
        // of the solution, where there is one.
        let fine = Coefficients::new(&disc, field, inputs.maps, true)?;
        let data = Rc::new(fine.point_data(&disc, velocity(finest, &disc)?)?);
        // The low-order operators of the levels, the finest last: the Jacobian.
        let jacobian = Rc::new(RefCell::new(Transport::low_order(
            &disc,
            Rc::clone(&data),
            Terms::Jacobian,
        )?));
        let symmetric = flow.is_none();
        let level_operators = levels[..finest]
            .iter()
            .enumerate()
            .map(|(l, level)| {
                let coefficients = Coefficients::new(level, field, inputs.maps, false)?;
                let data = Rc::new(coefficients.point_data(level, velocity(l, level)?)?);
                let mut op = Transport::low_order(level, data, Terms::Jacobian)?;
                op.share_assembly_buffer(&disc);
                Ok(SharedOperator(Rc::new(RefCell::new(op))))
            })
            .chain(std::iter::once(Ok(SharedOperator(Rc::clone(&jacobian)))))
            .collect::<Result<Vec<_>>>()?;
        let mut steady = jacobian.borrow().assemble_steady()?;
        steady.set_mult(parallel)?;
        install_matrix_vec_ops(&mut steady, parallel)?;
        // The global vectors of the transport, whose operations run on the threads (and those
        // of the vectors PETSc's solvers duplicate from the solution).
        let threaded = || -> Result<Vector> {
            let mut v = disc.global_vector()?;
            install_vec_ops(&mut v, parallel)?;
            Ok(v)
        };
        let dirichlet_values = local_with_dirichlet(&disc, &dirichlet)?;
        let mut lift = threaded()?;
        jacobian
            .borrow()
            .apply_local(&dirichlet_values, &mut lift)?;
        let free = disc.without_essential(mesh, finest)?;
        let edges = Arc::clone(jacobian.borrow().edges().expect("a low-order operator"));
        let mut afc = Afc::new(&disc, &free, edges, dirichlet_values, parallel)?;
        // The Jacobian of the Newton iterations, in the pattern of the low-order operator.
        let mut krylov = jacobian
            .borrow()
            .assemble_limited(afc.correction.linearization(), parallel)?;
        if let Some(resource) = options.get("-afc_ceed")? {
            afc.device = Some(ConvexDevice::new(
                &resource,
                &disc,
                &afc.correction,
                &jacobian.borrow(),
                &krylov,
            )?);
        }
        krylov.set_mult(parallel)?;
        install_matrix_vec_ops(&mut krylov, parallel)?;
        let lumped_mass = lumped_mass(&disc, &fine.porosity)?;
        let upwind_rate = upwind_rate(&disc, afc.correction.edges(), &lumped_mass)?;
        let equation = Equation {
            steady,
            lift,
            data: Rc::clone(&data),
            jacobian,
            afc: RefCell::new(afc),
            parallel: parallel.clone(),
            built_shift: 0.0,
            preconditioner_builds: 0,
            build_reasons: BuildReasons::default(),
            preconditioner_restores: 0,
            shifts: Vec::new(),
            new_stage: true,
            multigrid: None,
            krylov: None,
            source: SourceField::new(&disc)?,
            f: fine.source,
            porosity: fine.porosity,
            load,
            forcing: threaded()?,
            forcing_stale: true,
            work: threaded()?,
            stage_rate: threaded()?,
            rate: threaded()?,
            rate_shift: None,
            integral: Integral::new(
                0.0,
                zeros(&disc)?,
                local_zeros(&disc)?,
                disc.num_quadrature_points(),
            ),
            terms: None,
            stage_terms: Vec::new(),
            generations: 0,
            sink: None,
            built_sink: None,
            stage_before: None,
            setup_pending: false,
            lumped_mass,
            release: None,
            last_clamp: 0.0,
        };

        let mut ts = Ts::implicit(&disc.dm().comm(), equation, &krylov, &krylov)?;
        ts.set_options_prefix(&prefix)?;
        ts.set_type("bdf")?;
        ts.set_bdf_order(2)?;
        ts.set_problem_type(ProblemType::Nonlinear)?;
        ts.set_adapt_type(if time.adaptive { "basic" } else { "none" })?;
        ts.set_exact_final_time(ExactFinalTime::MatchStep)?;
        ts.set_time(0.0)?;
        ts.set_time_step(time.dt)?;
        let mut ksp = ts.snes()?.ksp()?;
        // GMRES also without advection: the Jacobian of the limiter is not symmetric where a
        // flux is at the room of a node.
        ksp.set_type("gmres")?;
        // The SNES sets the same operators when it solves; set here, configure_multigrid checks
        // the levels against them.
        ksp.set_operators(&krylov, &krylov)?;
        let mut multigrid = configure_multigrid(&mut ksp, mesh, &level_operators, symmetric)?;
        multigrid.set_mult(parallel)?;
        multigrid.install_vec_ops(parallel)?;
        ts.set_from_options()?;
        // The nonlinear solve to the tolerance of the linear solves, unless the options set its
        // tolerances (which set_from_options applied).
        let rtol = ksp.rtol()?;
        let [snes_rtol, snes_stol] = ts.snes()?.tolerances()?;
        let default = |name: &str, set: f64| -> Result<f64> {
            Ok(if options.get(name)?.is_some() {
                set
            } else {
                rtol
            })
        };
        let tolerances = (
            default("-snes_rtol", snes_rtol)?,
            default("-snes_stol", snes_stol)?,
        );
        let mut snes = ts.snes()?;
        snes.set_tolerances(tolerances.0, tolerances.1)?;
        snes.set_guarded_convergence_test(STAGNATION_WINDOW, STAGNATION_REDUCTION)?;
        let courant_limit = match options.get(COURANT_LIMIT_OPTION)? {
            None => f64::INFINITY,
            Some(value) => value
                .parse::<f64>()
                .ok()
                .filter(|limit| *limit > 0.0)
                .ok_or_else(|| {
                    PdeError::Unsupported(format!(
                        "PETSc option {COURANT_LIMIT_OPTION} of field '{}': {value:?} is not a \
                         positive number",
                        field.id
                    ))
                })?,
        };
        let without_interval_balance = match ts.type_name()?.as_str() {
            // `Integral` follows BDF of order 1 and of order 2; order 1 keeps the two history
            // points of order 2 and takes `a_2 = 0`, which is the one point recurrence.
            "bdf" => match ts.bdf_order()? {
                1 | 2 => None,
                order => Some(format!("the options chose BDF of order {order}")),
            },
            other => Some(format!("the options chose the TS type '{other}'")),
        };
        let fallback_order = match ts.type_name()?.as_str() {
            "bdf" => Some(ts.bdf_order()?).filter(|&order| order > 1),
            _ => None,
        };
        // One step per solve: each step is checked before the next (see `Problem::step_to`).
        ts.set_run_steps(1)?;
        // Unless the options replaced it, the multigrid preconditions the Jacobian at its own
        // shift; else the Jacobian is its own preconditioner matrix.
        if ksp.pc()?.type_name()? == "mg" {
            ts.set_jacobian_matrices(&krylov, multigrid.finest())?;
            ts.context_mut().multigrid = Some(multigrid);
        }
        ts.context_mut().krylov = Some(krylov);

        let mut u = threaded()?;
        u.set(field.initial)?;
        let integral = &ts.context().integral;
        let mark = Mark {
            t: 0.0,
            integral: integral.current().c.duplicate()?,
            fluxes: integral.current().g.duplicate()?,
            source: integral.current_source(&ts.context().f),
            c: u.duplicate()?,
            mass: 0.0,
            jumps: zeros(&disc)?,
            exchanged: Exchanged::default(),
            terms: Vec::new(),
            positivity: 0.0,
        };
        let coarse_of = levels[..finest]
            .iter()
            .enumerate()
            .map(|(l, level)| {
                let cells = level.num_quadrature_points() / level.points_per_cell().max(1);
                (0..cells).map(|e| mesh.coarse_cell(l, e)).collect()
            })
            .collect();
        let dirichlet_max = dirichlet.iter().fold(0.0_f64, |m, (_, v)| m.max(v.abs()));
        let mut problem = Problem {
            start: u.duplicate()?,
            ts,
            u,
            t: 0.0,
            dt: time.dt,
            adaptive: time.adaptive,
            failure: None,
            values: PointValues::new(&disc)?,
            free,
            disc,
            dirichlet,
            fluxes,
            conditions,
            facet_tags,
            boundary_fluxes: flow
                .map_or_else(Vec::new, |flow| flow.boundary_fluxes(finest).to_vec()),
            balance: OnceCell::new(),
            mark,
            without_interval_balance,
            levels,
            level_operators,
            coarse_of,
            sink_sources: Vec::new(),
            id: field.id.clone(),
            serial: SERIALS.fetch_add(1, Ordering::Relaxed),
            fallback_order,
            fallbacks: 0,
            recovered: 0,
            shortened: 0,
            restarts: 0,
            upwind_rate,
            courant_limit,
            clamped: 0.0,
            dirichlet_max,
            carried_mark: Vec::new(),
            carried_t: 0.0,
            petsc_options: solver.petsc_options.clone(),
            options,
        };
        problem.mark.mass = problem.total_mass()?;
        let Problem { ts, u, .. } = &mut problem;
        ts.context_mut().afc.get_mut().start_step(u, true)?;
        Ok(problem)
    }

    /// Sets the solution to the interpolant of `f` (its values at the nodes), as the initial
    /// condition instead of the uniform `FieldSpec::initial`. The Dirichlet values stay on their
    /// boundaries. Set later, it is the solution at the current time, from which the time
    /// integration starts afresh, and the interval of [`Problem::interval_balance`] starts
    /// there. Collective.
    ///
    /// Errors: [`PdeError::Poisoned`] after a failed [`Problem::step_to`].
    pub fn set_initial_condition(&mut self, f: impl Fn([f64; 3]) -> f64) -> Result<()> {
        self.ensure_usable()?;
        let set = self.disc.interpolate(f, &mut self.u);
        self.restart()?;
        set?;
        self.start_interval()
    }

    /// Changes the solution between two steps: `f` changes the global vector of the solution
    /// ([`Problem::solution`], without the essential dofs) in place, at the current time, and the
    /// time integration starts afresh from it, as after [`Problem::set_initial_condition`]: BDF2
    /// starts again with its first step, without the history of the steps before, and the rate of
    /// change is unknown until the next step ([`Problem::mass_balance`]). The operators, their
    /// matrices and the multigrid do not depend on the solution and are kept. The change is
    /// booked in the balance over the interval ([`Problem::interval_balance`]) as what
    /// `exchanged` says it exchanged: its amount, `int phi` of the change, is `exchanged.exchange`
    /// plus the resupply, which the caller makes sure of. Collective if `f` is.
    ///
    /// Errors: [`PdeError::Poisoned`] after a failed [`Problem::step_to`] (then `f` is not
    /// called), and the error of `f` (the solution may be changed in part, and the time
    /// integration starts afresh from it all the same, but nothing is booked: the balance over
    /// the interval is then off by the change).
    pub fn modify(
        &mut self,
        f: impl FnOnce(&mut Vector) -> Result<()>,
        exchanged: &Exchanged,
    ) -> Result<()> {
        self.ensure_usable()?;
        self.mark.jumps.axpy(-1.0, &self.u)?;
        let changed = f(&mut self.u);
        self.mark.jumps.axpy(1.0, &self.u)?;
        self.restart()?;
        changed?;
        let booked = &mut self.mark.exchanged;
        booked.exchange += exchanged.exchange;
        for (tag, amount) in &exchanged.resupply {
            match booked.resupply.iter_mut().find(|(t, _)| t == tag) {
                Some((_, sum)) => *sum += amount,
                None => booked.resupply.push((tag.clone(), *amount)),
            }
        }
        Ok(())
    }

    /// Starts the time integration afresh from the solution: without the history of the steps
    /// before, and with the rate of change unknown until the next step.
    fn restart(&mut self) -> Result<()> {
        self.ts.restart_step()?;
        self.restarts += 1;
        let equation = self.ts.context_mut();
        equation.rate_shift = None;
        equation.integral.restart();
        equation.afc.get_mut().start_step(&self.u, true)
    }

    /// The porosity of the field at the quadrature points of the local cells, in the layout of
    /// [`Discretization::quadrature_points`].
    pub(crate) fn porosity(&self) -> &[f64] {
        &self.ts.context().porosity
    }

    /// The source `f` (mM/s) at the quadrature points of the local cells, in the layout of
    /// [`Discretization::quadrature_points`], for writing: the steps use the values it holds,
    /// integrated with the porosity (`int phi f v`). Initially the values of `FieldSpec::source`.
    pub fn source_mut(&mut self) -> &mut [f64] {
        let equation = self.ts.context_mut();
        // Integrated again at the next residual.
        equation.forcing_stale = true;
        equation.integral.source_changes(&equation.f);
        &mut equation.f
    }

    /// Sets the element terms of the cells of `exchange` (an exchange with the field of this
    /// problem), in effect from now on until they are set again: per cell `i` (on the coarse
    /// element of the cell) a sink `-kappa[i] u` (1/s, implicit, lumped as the reaction: with
    /// backward Euler, which a step falls back to, no value becomes negative by it, however
    /// large `kappa[i] dt`) and a source of the amount rate
    /// `release[i]` (mM*um^2/s, explicit), distributed over the nodes of the element as the
    /// weights `w_ij / V_i` of [`Exchange`]. Of the nodes on Dirichlet boundaries the terms take
    /// and give nothing (the boundary holds them fixed): their share is part of what the terms
    /// carried ([`Problem::carried`]) and of the `exchange` of the balance, and minus it is the
    /// resupply of their tag ([`Problem::interval_balance`]), as [`Exchange::give_back`] books
    /// its changes. The sink is a part of the operator: its lumped
    /// diagonal is assembled into the steady terms and the operators of every level of the
    /// multigrid (from the coarse elements, which every level resolves); the multigrid is kept
    /// while the diagonal terms of the Jacobian stay within a factor of 2 of those it was built
    /// with (the rule of the shift, see [`Problem`]). The terms of one problem are those of one
    /// exchange. Collective.
    ///
    /// What the terms carry is integrated by the weights of the BDF steps, as the other terms of
    /// the balance: [`Problem::carried`] per cell, and the `exchange` of
    /// [`Problem::interval_balance`] in all.
    ///
    /// Errors (on every process): [`PdeError::Unsupported`] if `exchange` is not an exchange
    /// with this problem or not the exchange of the terms set before, `kappa` or `release` is not
    /// one value per cell, or a value is negative or not finite; [`PdeError::Poisoned`] after a
    /// failed [`Problem::step_to`].
    pub fn set_element_terms(
        &mut self,
        kappa: &[f64],
        release: &[f64],
        exchange: &Exchange,
    ) -> Result<()> {
        self.ensure_usable()?;
        let cells = exchange.cells();
        let before = self.ts.context().terms.clone();
        let valid = exchange
            .check(self, kappa.len())
            .and_then(|()| exchange.check(self, release.len()))
            .and_then(|()| match &before {
                Some(terms) if !Rc::ptr_eq(&terms.cells, cells) => Err(PdeError::Unsupported(
                    "element terms of another exchange than the terms set before".into(),
                )),
                _ => Ok(()),
            })
            .and_then(|()| {
                let invalid = |x: &f64| !x.is_finite() || *x < 0.0;
                match kappa.iter().chain(release).find(|x| invalid(x)) {
                    Some(x) => Err(PdeError::Unsupported(format!(
                        "an element term of {x}: the sink rates and the releases are finite and \
                         not negative"
                    ))),
                    None => Ok(()),
                }
            });
        exchange.collective(valid)?;
        let comm = self.disc.dm().comm();
        let changed = |old: Option<&Vec<f64>>, new: &[f64]| -> Result<bool> {
            let here = old.is_none_or(|old| old.as_slice() != new);
            Ok(comm.max_int(here.into())? > 0)
        };
        let new_sink = changed(before.as_ref().map(|t| &t.kappa), kappa)?;
        let new_release = changed(before.as_ref().map(|t| &t.release), release)?;
        if before.is_none() {
            let n = cells.len() + cells.tags.len();
            self.ts.context_mut().integral.resize_terms(n);
            self.mark.terms.resize(n, 0.0);
            self.carried_mark.resize(n, 0.0);
        }
        if new_sink {
            let sink = self.sink(cells, kappa)?;
            let equation = self.ts.context_mut();
            apply_sink(&self.level_operators, sink.as_deref())?;
            equation
                .jacobian
                .borrow()
                .reassemble_steady(&mut equation.steady)?;
            equation.sink = sink;
        }
        if new_release {
            let release = self.release_load(cells, release)?;
            let equation = self.ts.context_mut();
            equation.release = release;
            equation.forcing_stale = true;
        }
        self.ts.context_mut().terms = Some(ElementTerms {
            cells: Rc::clone(cells),
            kappa: kappa.to_vec(),
            release: release.to_vec(),
        });
        Ok(())
    }

    /// The lumped sink of the sink rates `kappa` of the cells `cells` on every level, as a new
    /// generation; `None` if every rate is zero. Collective.
    fn sink(&mut self, cells: &Cells, kappa: &[f64]) -> Result<Option<Rc<Sink>>> {
        let comm = self.disc.dm().comm();
        if comm.max_int(kappa.iter().any(|&k| k > 0.0).into())? == 0 {
            return Ok(None);
        }
        let finest = self.levels.len() - 1;
        if self.sink_sources.is_empty() {
            self.sink_sources = self.levels[..finest]
                .iter()
                .map(SourceField::new)
                .collect::<Result<_>>()?;
        }
        // The rate of each local coarse element.
        let elements = self.levels[0].num_quadrature_points() / self.levels[0].points_per_cell();
        let mut rates = vec![0.0; elements];
        for (&element, &k) in cells.coarse.iter().zip(kappa) {
            // Each element once (Exchange::new refuses an element listed twice); were it listed
            // twice, the sinks of its cells would add up, as on the finest level.
            rates[element] += k;
        }
        let mut levels = Vec::with_capacity(self.levels.len());
        for (l, source) in self.sink_sources.iter_mut().enumerate() {
            let level = &self.levels[l];
            let q = level.points_per_cell();
            let operator = self.level_operators[l].0.borrow();
            let porosity = operator.data().mass();
            for (k, value) in source.values_mut().iter_mut().enumerate() {
                *value = porosity[k] * rates[self.coarse_of[l][k / q]];
            }
            let mut share = vec![0.0; level.shared().local_size];
            source.apply_local(&mut share)?;
            levels.push(share);
        }
        // The finest level from the weights of the cells, as the rates of the terms.
        let mut share = vec![0.0; self.levels[finest].shared().local_size];
        cells.add_weighted(kappa, &mut share);
        let mut diagonal = self.disc.global_vector()?;
        local_sum(&self.disc, &share, &mut diagonal)?;
        levels.push(share);
        let equation = self.ts.context_mut();
        equation.generations += 1;
        Ok(Some(Rc::new(Sink {
            generation: equation.generations,
            levels,
            diagonal,
        })))
    }

    /// The source of the releases `release` of the cells `cells`: `sum_i release_i w_ij / V_i`
    /// of the free nodes, a global vector; `None` if every release is zero. Collective.
    fn release_load(&self, cells: &Cells, release: &[f64]) -> Result<Option<Rc<Vector>>> {
        let comm = self.disc.dm().comm();
        if comm.max_int(release.iter().any(|&r| r > 0.0).into())? == 0 {
            return Ok(None);
        }
        let per_volume: Vec<f64> = (release.iter().zip(cells.volumes()))
            .map(|(r, v)| if *v > 0.0 { r / v } else { 0.0 })
            .collect();
        let mut share = vec![0.0; self.disc.shared().local_size];
        cells.add_weighted(&per_volume, &mut share);
        let mut load = self.disc.global_vector()?;
        local_sum(&self.disc, &share, &mut load)?;
        Ok(Some(Rc::new(load)))
    }

    /// The amount the element terms ([`Problem::set_element_terms`]) carried into the field
    /// since the last [`Problem::start_carried`] (since t = 0 before the first), per cell of
    /// `exchange` (the exchange of the terms) into `out` (mM*um^2, positive into the field): the
    /// integral of `release_i - kappa_i int_(e_i) phi u` by the weights of the BDF steps, over
    /// every node of the element, the Dirichlet nodes included, whose share the field does not
    /// lose or gain (the boundary holds them) and the balance books as resupply
    /// ([`Problem::interval_balance`]). Zeros without terms. Collective.
    ///
    /// Errors (on every process): [`PdeError::Unsupported`] if `exchange` is not an exchange
    /// with this problem or not the exchange of the terms, or `out` is not one value per cell.
    pub fn carried(&self, exchange: &Exchange, out: &mut [f64]) -> Result<()> {
        let terms = &self.ts.context().terms;
        let valid = exchange.check(self, out.len()).and_then(|()| match terms {
            Some(terms) if !Rc::ptr_eq(&terms.cells, exchange.cells()) => {
                Err(PdeError::Unsupported(
                    "the amounts of the element terms of another exchange".into(),
                ))
            }
            _ => Ok(()),
        });
        exchange.collective(valid)?;
        let now = &self.ts.context().integral.current().terms;
        for (i, out) in out.iter_mut().enumerate() {
            let start = self.carried_mark.get(i).copied().unwrap_or(0.0);
            *out = now.get(i).copied().unwrap_or(0.0) - start;
        }
        Ok(())
    }

    /// Starts the amounts of [`Problem::carried`] and the time means of [`Problem::time_means`] at
    /// the current time. The integrals of the solution and of the element terms start from zero
    /// here (the start of the interval of [`Problem::interval_balance`] moved with them), so that
    /// what comes from now on keeps its digits however much came before. Collective.
    ///
    /// Errors: those of PETSc.
    pub fn start_carried(&mut self) -> Result<()> {
        let equation = self.ts.context_mut();
        let (c, terms) = equation.integral.rebase()?;
        self.carried_t = equation.integral.current().t;
        self.mark.integral.axpy(-1.0, &c)?;
        self.mark.terms.resize(terms.len(), 0.0);
        for (m, b) in self.mark.terms.iter_mut().zip(&terms) {
            *m -= b;
        }
        self.carried_mark = vec![0.0; terms.len()];
        Ok(())
    }

    /// The mean of the solution over each cell of `exchange` and over the time since the last
    /// [`Problem::start_carried`] (since t = 0 before the first), as the time integration
    /// integrated it (the weights of its BDF steps, the integral of the balance), into `out`
    /// (one value per cell, mM): the time mean of [`Exchange::means`]. Collective.
    ///
    /// Errors (on every process): [`PdeError::Unsupported`] if this problem is not the problem
    /// of the exchange or `out` is not one value per cell; [`PdeError::NotStepped`] before a step
    /// since the start; [`PdeError::Unsupported`] if the options chose a time integration other
    /// than `TSBDF` of order 1 or 2, whose steps the integral follows
    /// ([`Problem::without_interval_balance`] names it), and where the steps were not as
    /// `Integral` follows them.
    pub fn time_means(&self, exchange: &Exchange, out: &mut [f64]) -> Result<()> {
        exchange.collective(exchange.check(self, out.len()))?;
        if let Some(why) = &self.without_interval_balance {
            return Err(PdeError::Unsupported(format!(
                "no time means of field '{}' to drive the cells with, which follow the steps of \
                 BDF of order 1 or 2: {why}",
                self.id
            )));
        }
        let equation = self.ts.context();
        equation.integral.check()?;
        let now = equation.integral.current();
        let duration = now.t - self.carried_t;
        if duration <= 0.0 || duration.is_nan() {
            return Err(PdeError::NotStepped { t: self.t });
        }
        let scaled: Vec<(String, f64)> = self
            .dirichlet
            .iter()
            .map(|(tag, value)| (tag.clone(), value * duration))
            .collect();
        let mut c = local_with_dirichlet(&self.disc, &scaled)?;
        self.disc.dm().global_to_local(&now.c, &mut c)?;
        exchange.means_of(&c, out)?;
        for m in out.iter_mut() {
            *m /= duration;
        }
        Ok(())
    }

    /// The number of steps which left a value below zero beyond the tolerance of the solves and
    /// were taken again with backward Euler (see [`Problem::step_to`]).
    pub fn fallbacks(&self) -> u64 {
        self.fallbacks
    }

    /// The number of steps whose nonlinear solve did not converge, taken again with backward
    /// Euler and, where that did not converge either, in shorter steps (see
    /// [`Problem::step_to`]).
    pub fn recovered_steps(&self) -> u64 {
        self.recovered
    }

    /// The number of attempts of [`Problem::recovered_steps`] in shorter steps (2, 4, ...).
    pub fn shortened_attempts(&self) -> u64 {
        self.shortened
    }

    /// The amount which setting the values below zero within the tolerance of the solves to
    /// zero added after the steps, in all (mM*um^2, see [`Problem::step_to`]); over an interval,
    /// the `positivity` of [`Problem::interval_balance`].
    pub fn clamped_amount(&self) -> f64 {
        self.clamped
    }

    /// The state of the problem, to go back to ([`Problem::restore`]): the solution and its
    /// time, the size of the next step, the integrals of the steps and the starts of the
    /// interval of [`Problem::interval_balance`] and of [`Problem::carried`], the source, the
    /// element terms, and the state of the multigrid preconditioner. Collective.
    ///
    /// The history of the BDF steps is that of a restart only: PETSc's `TSBDF` does not give
    /// out its history, and [`Problem::restore`] starts the time integration afresh from the
    /// solution. A checkpoint where the time integration starts afresh (after
    /// [`Problem::new`], [`Problem::set_initial_condition`], [`Problem::modify`] and so
    /// [`Exchange::give_back`], or [`Problem::restore`]) is exact: the steps after a restore are
    /// those after the checkpoint, bit for bit ([`Checkpoint::exact`]); after other steps the
    /// steps after a restore start with the first step of BDF2.
    ///
    /// Errors: [`PdeError::Poisoned`] after a failed [`Problem::step_to`].
    pub fn checkpoint(&self) -> Result<Checkpoint> {
        self.ensure_usable()?;
        let equation = self.ts.context();
        Ok(Checkpoint {
            serial: self.serial,
            u: self.u.duplicate()?,
            t: self.t,
            dt: self.dt,
            exact: equation.integral.restarts(),
            integral: equation.integral.try_clone()?,
            mark: self.mark.try_clone()?,
            carried: self.carried_mark.clone(),
            carried_t: self.carried_t,
            f: equation.f.clone(),
            terms: equation.terms.clone(),
            sink: equation.sink.clone(),
            release: equation.release.clone(),
            built_shift: equation.built_shift,
            built_sink: equation.built_sink.clone(),
            stage_before: equation.stage_before,
        })
    }

    /// Goes back to the checkpoint `checkpoint` of this problem ([`Problem::checkpoint`]): its
    /// solution, time, integrals, starts of the intervals, source, element terms and
    /// multigrid (assembled and set up again if it was rebuilt since), from which the time
    /// integration starts afresh. The counts of steps, iterations and fallbacks go on.
    /// Collective.
    ///
    /// Errors: [`PdeError::Unsupported`] for a checkpoint of another problem;
    /// [`PdeError::Poisoned`] after a failed [`Problem::step_to`].
    pub fn restore(&mut self, checkpoint: &Checkpoint) -> Result<()> {
        self.ensure_usable()?;
        if checkpoint.serial != self.serial {
            return Err(PdeError::Unsupported(
                "a checkpoint of another problem".to_string(),
            ));
        }
        self.u.copy_from(&checkpoint.u)?;
        self.t = checkpoint.t;
        self.dt = checkpoint.dt;
        self.ts.set_time(checkpoint.t)?;
        self.ts.set_time_step(checkpoint.dt)?;
        let equation = self.ts.context_mut();
        equation.integral = checkpoint.integral.try_clone()?;
        equation.f.clone_from(&checkpoint.f);
        equation.forcing_stale = true;
        let sink_changed = generation(&equation.sink) != generation(&checkpoint.sink);
        equation.terms = checkpoint.terms.clone();
        equation.sink = checkpoint.sink.clone();
        equation.release = checkpoint.release.clone();
        if sink_changed {
            apply_sink(&self.level_operators, equation.sink.as_deref())?;
            equation
                .jacobian
                .borrow()
                .reassemble_steady(&mut equation.steady)?;
        }
        let rebuilt = equation.built_shift != checkpoint.built_shift
            || generation(&equation.built_sink) != generation(&checkpoint.built_sink);
        if let (true, Some(multigrid)) = (rebuilt, equation.multigrid.as_mut()) {
            // The matrices of the levels as they were: with the sink they were built with.
            apply_sink(&self.level_operators, checkpoint.built_sink.as_deref())?;
            multigrid.set_shift(checkpoint.built_shift)?;
            apply_sink(&self.level_operators, equation.sink.as_deref())?;
            equation.setup_pending = true;
            equation.preconditioner_restores += 1;
        }
        equation.built_shift = checkpoint.built_shift;
        equation.built_sink = checkpoint.built_sink.clone();
        equation.stage_before = checkpoint.stage_before;
        equation.new_stage = true;
        equation.last_clamp = 0.0;
        self.mark = checkpoint.mark.try_clone()?;
        self.carried_mark.clone_from(&checkpoint.carried);
        self.carried_t = checkpoint.carried_t;
        self.restart()
    }

    /// Steps to the time `t` (in s), the last steps shortened to end there (`TSAdapt` may split
    /// the remainder in two, rather than take a tiny last step). Fixed steps go on with
    /// `TimeSpec::dt` after it; adaptive steps with the adaptor's choice. Collective.
    ///
    /// No value of the solution is below zero after a step. Each step is checked when it ends,
    /// against the tolerance `eps`, the relative tolerance of the solves
    /// ([`Problem::linear_rtol`]) times the largest absolute value of the field, its Dirichlet
    /// values included: a step which leaves a value below `-eps` (BDF2 is not positivity
    /// preserving) is taken again from the same start with backward Euler, which is
    /// ([`Problem::fallbacks`]); values in `[-eps, 0)`, which the solves leave near zero, are set
    /// to zero, and the amount this adds is booked as `positivity` in the balance over the
    /// interval ([`Problem::interval_balance`], [`Problem::clamped_amount`]).
    ///
    /// Where advection dominates, the limited equations of a step whose Courant number is above
    /// about 1 lose the monotonicity of the low-order operator and Newton's method can stall
    /// (see `docs/methods/transport.md`). With the option `-afc_courant_limit c` (under the
    /// prefix of the field, `COURANT_LIMIT_OPTION`) the length of the steps is decided before
    /// they are solved, from the Courant number of the upwinding of a step, `dt` times
    /// [`Problem::upwind_rate`], the same on every process count: a fixed step of
    /// `TimeSpec::dt` beyond `c` is taken in as many equal steps of the time integration as
    /// bring it to `c` or below ([`Problem::steps_per_step`]), and adaptive steps are kept at
    /// most at `c`. Not by default: the rate overestimates the need where the limiter is not
    /// active (on the generated lobule a step of 15 s became 240 steps, which took 9.6 s in all
    /// before and 70 s after).
    ///
    /// As a safety net, a step whose nonlinear solve does not converge (the Newton iterations
    /// end when their residual fell by less than 10 % in 10 iterations, see
    /// [`petsc::Snes::set_guarded_convergence_test`]) is taken again from the same start: with
    /// backward Euler unless it was a step of backward Euler, and where that does not converge
    /// either in 2, 4, ... up to 256 steps of backward Euler, each checked as above
    /// ([`Problem::recovered_steps`], [`Problem::shortened_attempts`]); the steps after it go on
    /// as before (afresh after shorter steps). Whether such a step converges can depend on the
    /// number of processes; with `-afc_courant_limit 2` none was taken again in the tests.
    ///
    /// Errors: [`PdeError::InvalidTime`] if `t` is before the current time or not finite;
    /// [`PdeError::Negative`] if a step leaves a value below `-eps` also with backward Euler (or
    /// under a time integration of the options other than BDF, which cannot fall back to it; then
    /// [`Problem::time`] and [`Problem::solution`] are those at the start of the step);
    /// [`PdeError::Diverged`] if the solve of a step does not converge also in the shortest
    /// steps, or a solver raises the error the options ask for (naming the field, the time of
    /// the last step which succeeded, which [`Problem::time`] is then, and the converged reason
    /// of the solver), and [`PdeError::Petsc`]
    /// for other failures of PETSc. Each leaves the solvers in an unknown state: from then on
    /// the problem is poisoned, and [`Problem::step_to`] and [`Problem::set_initial_condition`]
    /// return [`PdeError::Poisoned`]; what it reached stays readable ([`Problem::time`],
    /// [`Problem::solution`], [`Problem::l2_error`], [`Problem::total_mass`]).
    pub fn step_to(&mut self, t: f64) -> Result<()> {
        self.ensure_usable()?;
        if !t.is_finite() || t < self.t {
            return Err(PdeError::InvalidTime { t, time: self.t });
        }
        if t == self.t {
            return Ok(());
        }
        // Negative data are not a failure of the steps: the problem stays usable.
        if let Some((value, tolerance)) = self.lowest()?
            && value < -tolerance
        {
            return Err(PdeError::NegativeData {
                field: self.id.clone(),
                t: self.t,
                value,
            });
        }
        let stepped = self.solve_to(t);
        if let Err(e) = &stepped {
            self.failure = Some(e.to_string());
        }
        stepped
    }

    /// The options of `SolverSpec::petsc_options` which no solver of this field read, named as
    /// the study writes them. PETSc sets an option whatever its name says and reports nothing,
    /// so a name which already carries the field's prefix (these options are written without
    /// it), a misspelt name, a name of another field and an option of a solver the options did
    /// not build are all dropped in silence, and the field is solved without them.
    ///
    /// The defaults of the problem are not checked: one of them is an option of BDF, and the
    /// options may choose another time integration. The options of the solvers are read in their
    /// `SetFromOptions` and, for the ones a preconditioner builds, in its `SetUp`, so ask this
    /// once the field has taken a step and not before. One options string is given to every
    /// field of a study, and the solvers of one field need not read what another's do, so an
    /// option is reached by the study if any field read it: it is the caller which holds every
    /// field that decides. Collective.
    pub fn unused_options(&self) -> Result<Vec<String>> {
        self.options
            .unused_of(&self.petsc_options, &self.disc.dm().comm())
            .map_err(Into::into)
    }

    /// [`PdeError::Poisoned`] if the time integration failed earlier.
    fn ensure_usable(&self) -> Result<()> {
        match &self.failure {
            Some(failure) => Err(PdeError::Poisoned {
                failure: failure.clone(),
                t: self.t,
            }),
            None => Ok(()),
        }
    }

    fn solve_to(&mut self, t: f64) -> Result<()> {
        self.ts.set_max_time(t)?;
        if !self.adaptive {
            // TSAdapt `none` keeps the step it last took, which may have been shortened to end
            // at the time before.
            self.ts.set_time_step(self.fixed_step())?;
        }
        let euler = self.bdf_order()? == Some(1);
        while self.t < t {
            if self.adaptive {
                // The adaptor's step, no longer than the upwinding allows.
                let limit = self.courant_limit / self.upwind_rate;
                if self.ts.time_step()? > limit {
                    self.ts.set_time_step(limit)?;
                }
            }
            let start = self.t;
            // The end of the step: at t if it would end after t or within rounding of it, as
            // TSSolve shortens it (TS_EXACTFINALTIME_MATCHSTEP).
            let dt = self.ts.time_step()?;
            let end = if start + dt >= t || (t - start - dt).abs() <= 10.0 * f64::EPSILON * dt {
                t
            } else {
                start + dt
            };
            if let Some(failure) = self.attempt(start, self.fallback_order, euler)? {
                self.recover(start, end, t, &failure)?;
            }
        }
        Ok(())
    }

    /// The number of steps each step of `TimeSpec::dt` is taken in (with fixed steps): the
    /// smallest whose Courant number of the upwinding (the step times [`Problem::upwind_rate`])
    /// is at most the limit of `COURANT_LIMIT_OPTION` (1 if it is not set). See
    /// [`Problem::step_to`].
    pub fn steps_per_step(&self) -> usize {
        let courant = self.dt * self.upwind_rate / self.courant_limit;
        if courant > 1.0 {
            courant.ceil().min(f64::from(u32::MAX)) as usize
        } else {
            1
        }
    }

    /// The step of the fixed steps: `TimeSpec::dt` in [`Problem::steps_per_step`] steps.
    fn fixed_step(&self) -> f64 {
        self.dt / self.steps_per_step() as f64
    }

    /// The largest rate of the upwinding of the advection over the free nodes,
    /// `max_i sum_j min(d_ij, |k_ij - k_ji| / 2) / m_i` (1/s; `m_i` the lumped mass of the
    /// porosity): times a step, its Courant number of the upwinding, which for an
    /// advection-dominated field is 1.5 to 1.9 times the Courant number `|w| dt / (phi h)` (`h`
    /// the nominal size of the cells), and zero where diffusion outweighs advection on every
    /// edge. The same on every process (up to the rounding of the sums over the processes).
    pub fn upwind_rate(&self) -> f64 {
        self.upwind_rate
    }

    /// Takes a step from the solution at `start`, the time of the problem: checks it for values
    /// below zero, takes it again with backward Euler where it left one beyond the tolerance
    /// (with `fallback`, the BDF order to go on with after it; `euler` says the step is one of
    /// backward Euler already), sets those within the tolerance to zero, and accepts it.
    /// Returns why its nonlinear solve did not converge, if it did not (also with backward
    /// Euler), and whether that solve was one of backward Euler: then the solution and time are
    /// put back to `start`, from which the time integration starts afresh. Collective.
    ///
    /// Errors: [`PdeError::Negative`] for a value below zero beyond the tolerance which backward
    /// Euler leaves too (or which the time integration cannot take again with it).
    fn attempt(
        &mut self,
        start: f64,
        fallback: Option<usize>,
        euler: bool,
    ) -> Result<Option<Failure>> {
        self.start.copy_from(&self.u)?;
        if let Some(reason) = self.step()? {
            self.put_back(start)?;
            return Ok(Some(Failure { reason, euler }));
        }
        let mut lowest = self.lowest()?;
        if let Some(value) = lowest.filter(|&(min, tolerance)| min < -tolerance) {
            let refused = match fallback {
                Some(order) => {
                    if let Some(reason) = self.fall_back(start, order)? {
                        self.put_back(start)?;
                        return Ok(Some(Failure {
                            reason: format!("{reason} (backward Euler, for a value below zero)"),
                            euler: true,
                        }));
                    }
                    lowest = self.lowest()?;
                    lowest.filter(|&(min, tolerance)| min < -tolerance)
                }
                None => Some(value),
            };
            if let Some((value, _)) = refused {
                let error = PdeError::Negative {
                    field: self.id.clone(),
                    t: self.t,
                    value,
                    fallback: fallback.is_some() || euler,
                };
                // What stays readable is the solution at the start of the step.
                self.u.copy_from(&self.start)?;
                self.t = start;
                return Err(error);
            }
        }
        let clamp = match lowest {
            Some(_) => self.clamp()?,
            None => 0.0,
        };
        self.end_step(clamp)?;
        Ok(None)
    }

    /// Puts the solution and time back to `start`, the start of a step whose solve failed (its
    /// solution in `self.start`), from which the time integration starts afresh. Collective.
    fn put_back(&mut self, start: f64) -> Result<()> {
        let steps = self.ts.step_number()?;
        self.u.copy_from(&self.start)?;
        self.t = start;
        self.ts.set_time(start)?;
        self.ts.set_step_number(steps)?;
        self.restart()
    }

    /// The order of the time integration if it is `TSBDF`.
    fn bdf_order(&self) -> Result<Option<usize>> {
        Ok(match self.ts.type_name()?.as_str() {
            "bdf" => Some(self.ts.bdf_order()?),
            _ => None,
        })
    }

    /// Takes the step from `start` to `end` whose nonlinear solve did not converge (`failure`)
    /// again: with backward Euler (if the time integration is `TSBDF` and the failed solve was
    /// not one already), and where its solve does not converge either, in 2, 4, ... up to
    /// `2^MAX_HALVINGS` steps of backward Euler (of the time integration of the options if it is
    /// not `TSBDF`), each checked as a step is ([`Problem::attempt`]); then goes on towards `t`
    /// with the steps and the order of the time integration, from the solution at `end` (afresh,
    /// after shorter steps). The solution and time are at `start` when called. Collective.
    ///
    /// Errors: [`PdeError::Diverged`] (naming the field, `start` and the reasons) if the solve
    /// of the shortest steps does not converge either, with the solution and time at `start`.
    fn recover(&mut self, start: f64, end: f64, t: f64, failure: &Failure) -> Result<()> {
        self.recovered += 1;
        let order = self.bdf_order()?;
        let checkpoint = self.checkpoint()?;
        let clamped = self.clamped;
        if order.is_some() {
            self.ts.set_bdf_order(1)?;
        }
        self.ts.set_max_time(end)?;
        // The step is not repeated as it failed: after backward Euler (or under a time
        // integration which is not BDF) in 2 steps at once.
        let mut halvings = u32::from(failure.euler || order.is_none());
        let last = loop {
            if halvings > 0 {
                self.shortened += 1;
            }
            let steps = 1_u32 << halvings;
            self.ts.set_time_step((end - start) / f64::from(steps))?;
            let mut failed = None;
            while self.t < end && failed.is_none() {
                if self.t > start {
                    // Each of the shorter steps a step of backward Euler from its own start:
                    // the history of the step before is dropped, and with it the state the
                    // limiter carries, so one shorter step cannot carry a failed state into the
                    // next. (`Integral` follows the steps either way since it follows BDF of
                    // order 1; the restarts are for the steps themselves, and dropping them
                    // would change the solution.)
                    self.restart_history()?;
                }
                failed = self.attempt(self.t, None, order.is_some())?;
            }
            match failed {
                None => break None,
                Some(_) if halvings == MAX_HALVINGS => break failed,
                Some(_) => {
                    halvings += 1;
                    self.restore(&checkpoint)?;
                    self.clamped = clamped;
                }
            }
        };
        if let Some(order) = order {
            self.ts.set_bdf_order(order)?;
        }
        self.ts.set_max_time(t)?;
        if let Some(last) = last {
            // What stays readable is the solution at the start of the step.
            self.restore(&checkpoint)?;
            self.clamped = clamped;
            let method = if order.is_some() {
                "backward Euler"
            } else {
                "the time integration of the options"
            };
            return Err(PdeError::Diverged {
                field: self.id.clone(),
                reason: format!(
                    "{}; with {method} in {} steps: {}",
                    failure.reason,
                    1_u32 << MAX_HALVINGS,
                    last.reason
                ),
                t: start,
            });
        }
        if self.adaptive {
            self.dt = self.ts.time_step()?;
        } else {
            self.ts.set_time_step(self.fixed_step())?;
        }
        if halvings > 0 {
            // BDF2 from the shorter steps to steps of dt would be unstable (a ratio of steps
            // above 1 + sqrt 2): afresh.
            self.restart_history()?;
        }
        Ok(())
    }

    /// Starts the steps of the time integration afresh after the step which ended at the
    /// solution, which stays the end of a step: the next step is one of backward Euler with the
    /// bounds of the limiter from the solution alone, as after [`Problem::restart`] (so that a
    /// [`Problem::checkpoint`] here is exact); the rate of change and the bounds of the balance
    /// at the end of the step stay those of the step which ended. Collective.
    fn restart_history(&mut self) -> Result<()> {
        self.ts.restart_step()?;
        self.restarts += 1;
        let equation = self.ts.context_mut();
        equation.integral.restart();
        equation.afc.get_mut().start_afresh(&self.u)
    }

    /// The smallest value of the solution and the tolerance of the positivity, if it is below
    /// zero: the relative tolerance of the solves ([`Problem::linear_rtol`]) times the largest
    /// absolute value of the field, its Dirichlet values included (a solve to that tolerance
    /// leaves errors of that size, also where the values are near zero). Collective.
    fn lowest(&self) -> Result<Option<(f64, f64)>> {
        let [min, max] = self.u.min_max()?;
        if min >= 0.0 {
            return Ok(None);
        }
        let largest = min.abs().max(max.abs()).max(self.dirichlet_max);
        Ok(Some((min, self.linear_rtol()? * largest)))
    }

    /// Takes the step from `start`, which left a value below zero beyond the tolerance, again
    /// from the same start with backward Euler (BDF1), then goes on with the BDF order `order`.
    /// The steps after it have the history of the steps of BDF2 (the solutions at the start
    /// and the end of the step). Returns why its nonlinear solve did not converge, if it did
    /// not (see [`Problem::step`]). Collective.
    fn fall_back(&mut self, start: f64, order: usize) -> Result<Option<String>> {
        let dt = self.t - start;
        let steps = self.ts.step_number()?;
        self.u.copy_from(&self.start)?;
        self.t = start;
        self.ts.set_time(start)?;
        self.ts.set_step_number(steps.saturating_sub(1))?;
        self.ts.set_bdf_order(1)?;
        // Without the stages of the step left behind, from the solution at the start, as
        // TSBDF restarts.
        self.restart()?;
        self.ts.set_time_step(dt)?;
        // The error of the step first: after an error the TS is not changed again.
        let stepped = self.step()?;
        self.ts.set_bdf_order(order)?;
        self.fallbacks += 1;
        Ok(stepped)
    }

    /// Sets the values of the solution below zero (within the tolerance) to zero, and returns
    /// the amount this adds, `int phi` of the change (mM*um^2). Collective.
    fn clamp(&mut self) -> Result<f64> {
        let equation = self.ts.context();
        let local = equation.lumped_mass.with_array(|m| {
            self.u.with_array_mut(|u| {
                let mut added = 0.0;
                for (u, m) in u.iter_mut().zip(m) {
                    if *u < 0.0 {
                        added -= m * *u;
                        *u = 0.0;
                    }
                }
                added
            })
        })??;
        Ok(self.disc.dm().comm().sum_real(local)?)
    }

    /// Accepts the step which ended at the solution: its stages in the integral, the amount
    /// `clamp` the positivity added after it, and the bounds of the next step. Collective.
    fn end_step(&mut self, clamp: f64) -> Result<()> {
        let equation = self.ts.context_mut();
        equation.integral.step(self.t);
        equation.integral.add_positivity(clamp);
        equation.last_clamp = clamp;
        self.clamped += clamp;
        equation.afc.get_mut().start_step(&self.u, false)
    }

    /// One step of the time integration (a solve of one step, see [`Ts::set_run_steps`]).
    /// Returns why its nonlinear solve did not converge, if it did not: the converged reason of
    /// the innermost solver which diverged (for example `SNES DIVERGED_MAX_IT`); then the
    /// solution is that of the failed iterations, and the time that of the start of the step.
    /// Collective.
    ///
    /// Errors: [`PdeError::Diverged`] if the solve raised an error of a solver which did not
    /// converge (the options asked for that, for example `-ksp_error_if_not_converged`): then
    /// the `TS` is failed, and the problem cannot step again.
    fn step(&mut self) -> Result<Option<String>> {
        let solved = self.ts.solve(&mut self.u);
        self.t = self.ts.time()?;
        match solved {
            Err(e) if e.code == sys::PETSC_ERR_NOT_CONVERGED => Err(PdeError::Diverged {
                field: self.id.clone(),
                reason: self.reason(&e.message)?,
                t: self.t,
            }),
            Err(e) => Err(e.into()),
            Ok(()) => {
                let reason = self.ts.converged_reason()?;
                if reason.diverged() {
                    return Ok(Some(self.reason(&reason.name)?));
                }
                if self.adaptive {
                    // Chosen after the step: not shortened.
                    self.dt = self.ts.time_step()?;
                }
                Ok(None)
            }
        }
    }

    /// Why the time integration failed: the converged reason of the innermost solver which
    /// diverged, else the first line of `message`.
    fn reason(&self, message: &str) -> Result<String> {
        let snes = self.ts.snes()?;
        let reasons = [
            ("KSP", snes.ksp()?.converged_reason()?),
            ("SNES", snes.converged_reason()?),
            ("TS", self.ts.converged_reason()?),
        ];
        Ok(reasons
            .iter()
            .find(|(_, reason)| reason.diverged())
            .map_or_else(
                || {
                    // The first line, without the name of the code (PETSc has none for
                    // PETSC_ERR_NOT_CONVERGED).
                    let line = message.lines().next().unwrap_or_default();
                    line.split_once(": ")
                        .filter(|(code, _)| code.starts_with("unknown error code"))
                        .map_or(line, |(_, text)| text)
                        .to_string()
                },
                |(solver, reason)| format!("{solver} {reason}"),
            ))
    }

    /// The time of the solution, in s.
    pub fn time(&self) -> f64 {
        self.t
    }

    /// The number of steps taken. Collective.
    pub fn steps(&self) -> Result<usize> {
        Ok(self.ts.step_number()?)
    }

    /// The number of linear (Krylov) iterations of all steps so far, failed ones included.
    /// Collective.
    pub fn linear_iterations(&self) -> Result<usize> {
        Ok(self.ts.linear_iterations()?)
    }

    /// The number of nonlinear (Newton) iterations of all steps so far, failed ones included:
    /// one per stage where the limiter of algebraic flux correction leaves the fluxes as they
    /// are, more where it limits them. Collective.
    pub fn nonlinear_iterations(&self) -> Result<usize> {
        Ok(self.ts.nonlinear_iterations()?)
    }

    /// The limiter of the antidiffusive fluxes: [`Limiter::Convex`], unless set. For tests.
    #[doc(hidden)]
    pub fn limiter(&self) -> Limiter {
        self.ts.context().afc.borrow().correction.limiter()
    }

    /// Sets the limiter of the antidiffusive fluxes, for the comparison of the limiters
    /// (`docs/methods/transport.md`). For tests.
    #[doc(hidden)]
    pub fn set_limiter(&mut self, limiter: Limiter) {
        let mut afc = self.ts.context_mut().afc.borrow_mut();
        afc.correction.set_limiter(limiter);
        afc.cached = None;
    }

    /// The relative tolerance of the solves of a step: [`SolverOptions::linear_rtol`] of
    /// [`Problem::new`], unless the PETSc options set another (`-ksp_rtol`, or `-snes_rtol` for
    /// the nonlinear solve). The nonlinear iterations of a step reduce the norm of its residual
    /// by it (see [`Problem`]).
    pub fn linear_rtol(&self) -> Result<f64> {
        Ok(self.ts.snes()?.tolerances()?[0])
    }

    /// The number of Jacobians built on the levels of the problem: one per level of the mesh,
    /// built once and kept for every step. For tests.
    #[doc(hidden)]
    pub fn operator_builds(&self) -> usize {
        self.levels
            .iter()
            .map(|level| level.shared().counts.jacobians.get())
            .sum()
    }

    /// The number of multigrid preconditioners configured over the levels of the problem: one,
    /// kept for every step (none if the options replace it). For tests.
    #[doc(hidden)]
    pub fn multigrid_builds(&self) -> usize {
        self.disc.shared().counts.multigrids.get()
    }

    /// The number of assemblies of the low-order Jacobian of the finest level into the matrix of
    /// the multigrid: one when the multigrid is configured (at shift 0), and one per build of
    /// the multigrid preconditioner at a new shift ([`Problem::preconditioner_builds`]). (The
    /// Jacobian of the Newton iterations, with the derivative of the limiter, is assembled at
    /// each iteration.) For tests.
    #[doc(hidden)]
    pub fn jacobian_assemblies(&self) -> usize {
        self.disc.shared().counts.jacobian_assemblies.get()
    }

    /// The number of times the multigrid preconditioner was built at a new shift: when the
    /// shift left the factor 2 either way around the shift it was built at (including the first
    /// Jacobian, as the multigrid is configured at shift 0), or two Jacobians in a row had a
    /// shift other than it, or a sink of the element terms which moved the diagonal beyond
    /// [`SINK_RANGE`]; none without multigrid. Counted apart from
    /// [`Problem::preconditioner_builds_by_reason`], which adds up to it. For tests.
    #[doc(hidden)]
    pub fn preconditioner_builds(&self) -> usize {
        self.ts.context().preconditioner_builds
    }

    /// The builds of the multigrid preconditioner at a new shift so far, by their reason
    /// ([`BuildReasons`]); all zero without multigrid (when the PETSc options chose another
    /// preconditioner). The same on every process.
    pub fn preconditioner_builds_by_reason(&self) -> BuildReasons {
        self.ts.context().build_reasons
    }

    /// The number of [`Problem::restore`]s which put back the multigrid of their checkpoint (its
    /// levels assembled again, and set up again at the next Jacobian) because it was built again
    /// since: not builds of [`Problem::preconditioner_builds_by_reason`]. For the measurements of
    /// the solver.
    #[doc(hidden)]
    pub fn preconditioner_restores(&self) -> u64 {
        self.ts.context().preconditioner_restores
    }

    /// The number of times the time integration started afresh, its next step one of backward
    /// Euler without the history of the steps before: after [`Problem::set_initial_condition`],
    /// [`Problem::modify`] and [`Problem::restore`], and within the steps after a failed solve
    /// or a step which fell back to backward Euler. For the measurements of the solver.
    #[doc(hidden)]
    pub fn restarts(&self) -> u64 {
        self.restarts
    }

    /// The shifts the time integration evaluated the Jacobian at, one per stage (its first Newton
    /// iteration), in order. For tests.
    #[doc(hidden)]
    pub fn jacobian_shifts(&self) -> &[f64] {
        &self.ts.context().shifts
    }

    /// The size of the next step (in s), before it is shortened to end at a requested time: the
    /// fixed `TimeSpec::dt`, or the latest choice of the adaptor.
    pub fn time_step(&self) -> f64 {
        self.dt
    }

    /// The solution: a global vector of [`Problem::discretization`], without the essential dofs.
    pub fn solution(&self) -> &Vector {
        &self.u
    }

    /// The discretization of the field: the finest level, with the Dirichlet tags essential.
    pub fn discretization(&self) -> &Discretization {
        &self.disc
    }

    /// The L2 norm of the error of the solution against `exact(x, t)` at the current time, by
    /// the quadrature of the discretization. Collective.
    pub fn l2_error(&self, exact: impl Fn([f64; 3], f64) -> f64) -> Result<f64> {
        let values = self.point_values()?;
        let local: f64 = values
            .iter()
            .zip(self.disc.quadrature_points())
            .zip(self.disc.quadrature_weights())
            .map(|((u, &x), w)| w * (u - exact(x, self.t)).powi(2))
            .sum();
        Ok(self.disc.dm().comm().sum_real(local)?.sqrt())
    }

    /// The L2 norm of the solution at the current time (in mM*um), by the quadrature of the
    /// discretization: [`Problem::l2_error`] against zero. Collective.
    pub fn l2_norm(&self) -> Result<f64> {
        self.l2_error(|_, _| 0.0)
    }

    /// The solution as a new local vector of [`Problem::discretization`]: the entries of the
    /// local cells, ghosts and Dirichlet values included. For viewers: the field of the DM is
    /// named after the field id and its component after the unit, `mM`, and the vector has an
    /// empty name, so that a VTK viewer names its point data `<field id>.mM`. Collective.
    pub fn local_solution(&self) -> Result<Vector> {
        let mut local = local_with_dirichlet(&self.disc, &self.dirichlet)?;
        self.disc.dm().global_to_local(&self.u, &mut local)?;
        local.set_name("")?;
        Ok(local)
    }

    /// The solution into `local`, a local vector of [`Problem::discretization`], as
    /// [`Problem::local_solution`] gives it, without a new vector. Collective.
    pub(crate) fn local_solution_into(&self, local: &mut Vector) -> Result<()> {
        local.set(0.0)?;
        for (tag, value) in &self.dirichlet {
            self.disc.set_essential_values(local, tag, *value)?;
        }
        self.disc.dm().global_to_local(&self.u, local)?;
        Ok(())
    }

    /// The solution at each local vertex of the finest level, in the order of the local vertices
    /// (depth 0), ghosts and Dirichlet values included: the input of
    /// `mesh::Mesh::gather_vertex_values`. Collective.
    pub fn vertex_values(&self) -> Result<Vec<f64>> {
        let local = self.local_solution()?;
        let dm = self.disc.dm();
        let vertices = dm.depth_stratum(0)?;
        let offsets = vertices
            .map(|v| dm.local_dofs(v).map(|dofs| dofs.start))
            .collect::<petsc::Result<Vec<_>>>()?;
        Ok(local.with_array(|u| offsets.iter().map(|&i| u[i]).collect())?)
    }

    /// The amount of substance in the domain, `int phi u`: the integral of the solution weighed
    /// by the porosity (in mM*um^2), whose rate of change is [`MassBalance::storage_rate`].
    /// Collective.
    pub fn total_mass(&self) -> Result<f64> {
        let values = self.point_values()?;
        let local: f64 = values
            .iter()
            .zip(&self.ts.context().porosity)
            .zip(self.disc.quadrature_weights())
            .map(|((u, phi), w)| w * phi * u)
            .sum();
        Ok(self.disc.dm().comm().sum_real(local)?)
    }

    /// The mass balance at the end of the last step, from the discrete equations: the rate of
    /// change of [`Problem::total_mass`], the sources, the inflow through each tag of the
    /// boundary and the defect of the advecting velocity (see [`MassBalance`]). Its operators and
    /// the edges of the boundary by tag are built at the first call and kept. Collective.
    ///
    /// Errors: [`PdeError::NotStepped`] before the first step, and before the first step after
    /// [`Problem::set_initial_condition`]; [`PdeError::Poisoned`] after a failed
    /// [`Problem::step_to`].
    pub fn mass_balance(&self) -> Result<MassBalance> {
        self.ensure_usable()?;
        let equation = self.ts.context();
        let Some(shift) = equation.rate_shift else {
            return Err(PdeError::NotStepped { t: self.t });
        };
        // The BDF derivative is affine in the solution: u_t = shift u + (u_t - shift u) of the
        // last Jacobian.
        let mut rate = self.disc.global_vector()?;
        rate.set(0.0)?;
        rate.axpy(1.0, &equation.rate)?;
        rate.axpy(shift, &self.u)?;
        let mut c_t = self.disc.local_vector()?;
        c_t.set(0.0)?;
        self.disc.dm().global_to_local(&rate, &mut c_t)?;
        let c = self.local_solution()?;
        let balance = self.balance()?;
        let mut afc = equation.afc.borrow_mut();
        // The limiter of the step which ended at the solution.
        let fluxes = afc.fluxes(&self.u, &rate, true)?;
        let mut balance = balance.compute(&State {
            f: &equation.f,
            porosity: &equation.porosity,
            c: &c,
            c_t: &c_t,
            fluxes,
            values: &self.values,
            duration: 1.0,
        })?;
        drop(afc);
        // The rates of the element terms at the solution, and the change of the solution after
        // the step by its positivity in the derivative of the BDF formula there.
        if let Some(terms) = &equation.terms {
            let mut rates = vec![0.0; terms.cells.len() + terms.cells.tags.len()];
            c.with_array(|c| {
                terms
                    .cells
                    .rates(&terms.kappa, &terms.release, c, &mut rates)
            })?;
            let zero = vec![0.0; rates.len()];
            let rates = self.terms_exchanged(&rates, &zero, 1.0)?;
            balance.exchange = rates.exchange;
            book_resupply(&mut balance, &rates.resupply);
        }
        balance.positivity = shift * equation.last_clamp;
        Ok(balance)
    }

    /// What the element terms exchanged, from the integrals of their rates `now` and at a start
    /// `start` (see [`Cells::rates`]), times `scale`: the amount over every node of the
    /// elements, and per Dirichlet tag minus the share of its nodes, which its values resupply,
    /// summed over the processes. Nothing without element terms. Collective.
    fn terms_exchanged(&self, now: &[f64], start: &[f64], scale: f64) -> Result<Exchanged> {
        let Some(terms) = &self.ts.context().terms else {
            return Ok(Exchanged::default());
        };
        let comm = self.disc.dm().comm();
        let n = terms.cells.len();
        let change = |k: usize| scale * (now[k] - start.get(k).copied().unwrap_or(0.0));
        let exchange = comm.sum_real((0..n).map(change).sum())?;
        let resupply = (terms.cells.tags.iter().enumerate())
            .map(|(t, tag)| Ok((tag.clone(), -comm.sum_real(change(n + t))?)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Exchanged { exchange, resupply })
    }

    /// The time the interval of [`Problem::interval_balance`] starts at (s).
    pub fn interval_start(&self) -> f64 {
        self.mark.t
    }

    /// Starts the interval of [`Problem::interval_balance`] at the current time. Collective.
    ///
    /// Errors: [`PdeError::Poisoned`] after a failed [`Problem::step_to`].
    pub fn start_interval(&mut self) -> Result<()> {
        self.ensure_usable()?;
        let mass = self.total_mass()?;
        let jumps = zeros(&self.disc)?;
        let equation = self.ts.context();
        let now = equation.integral.current();
        self.mark = Mark {
            t: now.t,
            integral: now.c.duplicate()?,
            fluxes: now.g.duplicate()?,
            source: equation.integral.current_source(&equation.f),
            c: self.u.duplicate()?,
            mass,
            jumps,
            exchanged: Exchanged::default(),
            terms: now.terms.clone(),
            positivity: now.positivity,
        };
        Ok(())
    }

    /// Why the problem gives no [`Problem::interval_balance`] and no [`Problem::time_means`]
    /// (the options chose a time integration other than `TSBDF` of order 1 or 2, whose steps
    /// `Integral` follows), or `None`.
    pub fn without_interval_balance(&self) -> Option<&str> {
        self.without_interval_balance.as_deref()
    }

    /// The mass balance over the interval from [`Problem::interval_start`] to the current time,
    /// each term its mean rate there (the amount over the length of the interval, in
    /// mM*um^2/s): `storage_rate` the change of [`Problem::total_mass`]; `source`, the inflows
    /// and `advection_defect` the terms of the steps, integrated by the weights of the BDF
    /// steps (`Integral`); `exchange` and [`BoundaryInflow::resupply`] what the changes of
    /// [`Problem::modify`] booked. The interval starts at t = 0, then at every
    /// [`Problem::start_interval`] and [`Problem::set_initial_condition`]. Collective.
    ///
    /// Errors: [`PdeError::NotStepped`] for an interval of no length; [`PdeError::Poisoned`]
    /// after a failed [`Problem::step_to`]; [`PdeError::Unsupported`] if the options chose
    /// another time integration than `TSBDF` of order 1 or 2
    /// ([`Problem::without_interval_balance`]), and if the steps were not as `Integral`
    /// follows them.
    pub fn interval_balance(&self) -> Result<MassBalance> {
        self.ensure_usable()?;
        if let Some(why) = &self.without_interval_balance {
            return Err(PdeError::Unsupported(format!(
                "no mass balance over an interval, which follows the steps of BDF of order 1 \
                 or 2: {why}"
            )));
        }
        let equation = self.ts.context();
        equation.integral.check()?;
        let now = equation.integral.current();
        let duration = now.t - self.mark.t;
        if duration <= 0.0 || duration.is_nan() {
            return Err(PdeError::NotStepped { t: self.t });
        }
        // The integrals of the solution, the Dirichlet values included, and of the source.
        let mut integral = now.c.duplicate()?;
        integral.axpy(-1.0, &self.mark.integral)?;
        let scaled: Vec<(String, f64)> = self
            .dirichlet
            .iter()
            .map(|(tag, value)| (tag.clone(), value * duration))
            .collect();
        let mut c = local_with_dirichlet(&self.disc, &scaled)?;
        self.disc.dm().global_to_local(&integral, &mut c)?;
        let mut f = equation.integral.current_source(&equation.f);
        for (f, start) in f.iter_mut().zip(&self.mark.source) {
            *f -= start;
        }
        // The change of the steps: of the solution, but the changes between them.
        let mut change = self.u.duplicate()?;
        change.axpy(-1.0, &self.mark.c)?;
        change.axpy(-1.0, &self.mark.jumps)?;
        let mut c_t = self.disc.local_vector()?;
        c_t.set(0.0)?;
        self.disc.dm().global_to_local(&change, &mut c_t)?;
        let mut fluxes = now.g.duplicate()?;
        fluxes.axpy(-1.0, &self.mark.fluxes)?;
        let mut balance = self.balance()?.compute(&State {
            f: &f,
            porosity: &equation.porosity,
            c: &c,
            c_t: &c_t,
            fluxes: &fluxes,
            values: &self.values,
            duration,
        })?;
        balance.storage_rate = self.total_mass()? - self.mark.mass;
        balance.exchange = self.mark.exchanged.exchange;
        book_resupply(&mut balance, &self.mark.exchanged.resupply);
        // What the element terms carried, and the share of the Dirichlet nodes.
        let carried = self.terms_exchanged(&now.terms, &self.mark.terms, 1.0)?;
        balance.exchange += carried.exchange;
        book_resupply(&mut balance, &carried.resupply);
        balance.positivity = now.positivity - self.mark.positivity;
        balance.storage_rate /= duration;
        balance.source /= duration;
        balance.advection_defect /= duration;
        balance.exchange /= duration;
        balance.positivity /= duration;
        for inflow in &mut balance.boundary {
            inflow.advective /= duration;
            inflow.diffusive /= duration;
            inflow.resupply /= duration;
        }
        Ok(balance)
    }

    /// The tags of the boundary of every mass balance of the problem ([`MassBalance::boundary`]
    /// of [`Problem::mass_balance`] and [`Problem::interval_balance`]), in their order: the tags
    /// of the conditions, then the other tags of facets of the mesh which mark facets of the
    /// boundary, then [`crate::UNTAGGED`] if facets of the boundary have no tag. Known before
    /// the first step, without the operators of the balance. Collective.
    pub fn balance_tags(&self) -> Result<Vec<String>> {
        Ok(BoundaryEntries::new(&self.disc, &self.conditions, &self.facet_tags)?.tags())
    }

    /// The operators of the mass balance, built at the first call and kept. Collective at the
    /// first call.
    fn balance(&self) -> Result<&Balance> {
        let equation = self.ts.context();
        if self.balance.get().is_none() {
            let dirichlet: Vec<&str> = self.dirichlet.iter().map(|(t, _)| t.as_str()).collect();
            let fluxes: Vec<(&str, f64)> =
                self.fluxes.iter().map(|(t, q)| (t.as_str(), *q)).collect();
            let balance = Balance::new(&Setup {
                disc: &self.disc,
                free: &self.free,
                data: &equation.data,
                conditions: &self.conditions,
                dirichlet: &dirichlet,
                fluxes: &fluxes,
                facet_tags: &self.facet_tags,
                boundary_fluxes: &self.boundary_fluxes,
                edges: &Arc::clone(equation.afc.borrow().correction.edges()),
            })?;
            self.balance.get_or_init(|| balance);
        }
        Ok(self.balance.get().expect("built above"))
    }

    /// The solution at the quadrature points of the local cells, Dirichlet values included.
    fn point_values(&self) -> Result<Vec<f64>> {
        let local = self.local_solution()?;
        let mut values = vec![0.0; self.disc.num_quadrature_points()];
        self.values.apply(&local, &mut values)?;
        Ok(values)
    }
}

/// Sets the sink `sink` (none: zero) on the operators `levels` of the levels of a problem, coarse
/// first.
fn apply_sink(levels: &[SharedOperator], sink: Option<&Sink>) -> Result<()> {
    for (l, level) in levels.iter().enumerate() {
        let share = sink.map(|s| s.levels[l].as_slice());
        level.0.borrow_mut().set_sink(share)?;
    }
    Ok(())
}

/// [`Problem::upwind_rate`] of the edges `edges` of `disc` with the lumped mass `mass` (a global
/// vector without the essential dofs). Collective.
fn upwind_rate(disc: &Discretization, edges: &Edges, mass: &Vector) -> Result<f64> {
    let mut local = disc.local_vector()?;
    local.set(0.0)?;
    local.with_array_mut(|sums| {
        for ([i, j], w) in edges.upwinding() {
            sums[i] += w;
            sums[j] += w;
        }
    })?;
    let mut sums = disc.global_vector()?;
    sums.set(0.0)?;
    disc.dm()
        .local_to_global(&local, InsertMode::Add, &mut sums)?;
    let rate = sums.with_array(|sums| {
        mass.with_array(|mass| {
            sums.iter()
                .zip(mass)
                .filter(|&(_, &m)| m > 0.0)
                .fold(0.0_f64, |rate, (s, m)| rate.max(s / m))
        })
    })??;
    Ok(disc.dm().comm().max_real(rate)?)
}

/// The shares `share` of the processes (entries of local vectors of `disc`) summed into the
/// global vector `global`, without the essential dofs. Collective.
fn local_sum(disc: &Discretization, share: &[f64], global: &mut Vector) -> Result<()> {
    let mut local = disc.local_vector()?;
    local.with_array_mut(|l| l.copy_from_slice(share))?;
    global.set(0.0)?;
    disc.dm().local_to_global(&local, InsertMode::Add, global)?;
    Ok(())
}

/// Books the amounts `resupply` (per tag) as resupply through the tags of `balance`.
fn book_resupply(balance: &mut MassBalance, resupply: &[(String, f64)]) {
    for (tag, amount) in resupply {
        match balance.boundary.iter_mut().find(|b| &b.tag == tag) {
            Some(inflow) => inflow.resupply += amount,
            None => balance.boundary.push(BoundaryInflow {
                tag: tag.clone(),
                advective: 0.0,
                diffusive: 0.0,
                resupply: *amount,
            }),
        }
    }
}

/// The first tag of `flows` (net flows into the domain by tag) with inflow which `fixed` does not
/// list. A tag whose flow is at most `INFLOW_THRESHOLD` of the largest one counts as without
/// flow: its sign is rounding, which may differ between process counts and builds.
fn inflow_without_dirichlet<'a>(flows: &'a [(String, f64)], fixed: &[&str]) -> Option<&'a str> {
    let largest = flows.iter().fold(0.0_f64, |m, (_, q)| m.max(q.abs()));
    flows
        .iter()
        .find(|(tag, q)| *q > INFLOW_THRESHOLD * largest && !fixed.contains(&tag.as_str()))
        .map(|(tag, _)| tag.as_str())
}

/// The options prefix of the field `id`: `<id>_`.
fn options_prefix(id: &str) -> Result<String> {
    let valid = id.starts_with(|c: char| c.is_ascii_alphabetic())
        && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if valid {
        Ok(format!("{id}_"))
    } else {
        Err(PdeError::Unsupported(format!(
            "field id '{id}': it names the PETSc options prefix of the field, so it starts with \
             an ASCII letter and has ASCII letters, digits and '_' only"
        )))
    }
}

/// Whether the entries of `a` and `b` on this process are equal.
fn same(a: &impl AsVec, b: &Vector) -> Result<bool> {
    Ok(b.local_entries_equal(a)?)
}

/// A global vector of `disc` of zeros.
fn zeros(disc: &Discretization) -> Result<Vector> {
    let mut zeros = disc.global_vector()?;
    zeros.set(0.0)?;
    Ok(zeros)
}

/// The lumped mass `m_j = int phi v_j` of `disc` with the porosity `porosity` at its quadrature
/// points: a global vector, with which `int phi u = sum_j m_j u_j` of the free nodes. Collective.
fn lumped_mass(disc: &Discretization, porosity: &[f64]) -> Result<Vector> {
    let mut source = SourceField::new(disc)?;
    source.values_mut().copy_from_slice(porosity);
    let mut lumped = disc.global_vector()?;
    source.apply(&mut lumped)?;
    Ok(lumped)
}

/// A local vector of `disc` of zeros.
fn local_zeros(disc: &Discretization) -> Result<Vector> {
    let mut zeros = disc.local_vector()?;
    zeros.set(0.0)?;
    Ok(zeros)
}

/// A local vector of `disc` with the Dirichlet values `dirichlet` (in order) and zeros.
fn local_with_dirichlet(disc: &Discretization, dirichlet: &[(String, f64)]) -> Result<Vector> {
    let mut local = disc.local_vector()?;
    local.set(0.0)?;
    for (tag, value) in dirichlet {
        disc.set_essential_values(&mut local, tag, *value)?;
    }
    Ok(local)
}

/// The coefficients of a field at the quadrature points of a discretization (see [`Problem`]).
struct Coefficients {
    porosity: Vec<f64>,
    diffusion: Vec<f64>,
    decay: Vec<f64>,
    /// Of the finest level only (empty on the others).
    source: Vec<f64>,
}

impl Coefficients {
    /// The coefficients of `field` on `disc` from `maps`, with the source if `source`.
    /// Collective.
    ///
    /// Errors (on every process): [`PdeError::Map`], naming the field and the coefficient.
    fn new(disc: &Discretization, field: &FieldSpec, maps: &Maps, source: bool) -> Result<Self> {
        let values = |name: &str, c: &Coefficient| {
            coefficient_values(disc, c, maps).map_err(|e| match e {
                PdeError::Map { message } => PdeError::Map {
                    message: format!("field '{}', {name}: {message}", field.id),
                },
                e => e,
            })
        };
        Ok(Coefficients {
            porosity: values("porosity", &field.porosity)?,
            diffusion: values("diffusion", &field.diffusion)?,
            decay: values("decay", &field.decay)?,
            source: if source {
                values("source", &field.source)?
            } else {
                Vec::new()
            },
        })
    }

    /// The data of the operator: mass `phi`, reaction `phi k` and diffusion `phi d I`; and,
    /// with `advection`, its velocity and the backflow term on the boundary. Collective.
    fn point_data(
        &self,
        disc: &Discretization,
        advection: Option<Advection<'_>>,
    ) -> Result<PointData> {
        let scaled = |c: &[f64]| -> Vec<f64> {
            c.iter()
                .zip(&self.porosity)
                .map(|(c, phi)| phi * c)
                .collect()
        };
        let data = PointData::isotropic(
            disc,
            &self.porosity,
            &scaled(&self.decay),
            &scaled(&self.diffusion),
        );
        Ok(match advection {
            Some(Advection {
                velocity,
                boundary_fluxes,
                dirichlet,
            }) => data.with_velocity(velocity.to_vec()).with_backflow(
                disc,
                boundary_fluxes,
                dirichlet,
            )?,
            None => data,
        })
    }
}

/// The flow of a level, for the advection of a field.
#[derive(Clone, Copy)]
struct Advection<'a> {
    /// At the quadrature points.
    velocity: &'a [[f64; 3]],
    /// The flux out of the domain through each facet of the boundary, sorted by facet
    /// ([`Flow::boundary_fluxes`]).
    boundary_fluxes: &'a [(Point, f64)],
    /// The Dirichlet tags of the field.
    dirichlet: &'a [&'a str],
}

/// The start of the interval of [`Problem::interval_balance`], and what changed the solution
/// since then besides the steps.
#[derive(Debug)]
struct Mark {
    /// The time of the start (s).
    t: f64,
    /// The integrals of the steps ([`Integral`]) at the start: of the solution (a global
    /// vector), of the limited fluxes (this process's share, a local vector), and of the source
    /// at the quadrature points.
    integral: Vector,
    fluxes: Vector,
    source: Vec<f64>,
    /// The solution at the start: a global vector.
    c: Vector,
    /// `int phi u` at the start.
    mass: f64,
    /// The sum of the changes of [`Problem::modify`] since the start: a global vector.
    jumps: Vector,
    /// What they exchanged, the resupply summed by tag.
    exchanged: Exchanged,
    /// The integrals of the rates of the element terms and of the positivity at the start (see
    /// [`Integral`]).
    terms: Vec<f64>,
    positivity: f64,
}

impl Mark {
    /// A copy. Collective.
    fn try_clone(&self) -> Result<Mark> {
        Ok(Mark {
            t: self.t,
            integral: self.integral.duplicate()?,
            fluxes: self.fluxes.duplicate()?,
            source: self.source.clone(),
            c: self.c.duplicate()?,
            mass: self.mass,
            jumps: self.jumps.duplicate()?,
            exchanged: self.exchanged.clone(),
            terms: self.terms.clone(),
            positivity: self.positivity,
        })
    }
}

/// The equation of a [`Problem`] for its `TS`, by algebraic flux correction:
/// `F(u, u_t) = M_L u_t + S_L u - g(u, u_t) - int phi f v - int_Gamma q v`, with the low-order
/// steady terms `S_L = A_w + K_(phi d) + D + R_L` and the limited antidiffusive fluxes `g` (see
/// [`Problem`]).
#[derive(Debug)]
struct Equation {
    /// `S_L` assembled, on the dofs without the essential ones.
    steady: Matrix,
    /// The steady terms of the Dirichlet values: [`Transport::apply_local`] of the steady
    /// terms to the local vector of the Dirichlet values and zeros.
    lift: Vector,
    /// The coefficients of the finest level.
    data: Rc<PointData>,
    /// The low-order Jacobian `shift M_L + S_L`, the finest level of the multigrid.
    jacobian: Rc<RefCell<Transport>>,
    /// The limited fluxes.
    afc: RefCell<Afc>,
    /// The threads of the process: of the limiter, the values of the Jacobian and the multiply
    /// of the assembled matrices.
    parallel: Parallel,
    /// The shift the multigrid preconditioner was built at, and the matrices of its levels
    /// assembled at: within the factor [`PRECONDITIONER_RANGE`] of the shift of the time
    /// integration.
    built_shift: f64,
    /// The number of builds of the preconditioner at a new shift, and the same builds by their
    /// reason (counted apart, see [`Problem::preconditioner_builds_by_reason`]).
    preconditioner_builds: usize,
    build_reasons: BuildReasons,
    /// The number of restores which put the multigrid of their checkpoint back (see
    /// [`Problem::preconditioner_restores`]).
    preconditioner_restores: u64,
    /// The shifts of the Jacobians of the stages of the time integration, in order (see
    /// [`Problem::jacobian_shifts`]).
    shifts: Vec<f64>,
    /// Whether the next Jacobian is the first of a stage.
    new_stage: bool,
    /// The multigrid preconditioner of the Jacobian, unless the options chose another one.
    multigrid: Option<Multigrid>,
    /// The Jacobian with the derivative of the limiter, which the Krylov method applies (and,
    /// without multigrid, its preconditioner is built from), assembled at each Newton iteration.
    krylov: Option<Matrix>,
    /// `phi f` at the points, integrated.
    source: SourceField,
    /// The source `f` at the points (see [`Problem::source_mut`]).
    f: Vec<f64>,
    /// The porosity `phi` at the points.
    porosity: Vec<f64>,
    /// The load of the boundary fluxes, if any.
    load: Option<Vector>,
    /// The forcing of the equation, `int phi f v + int_Gamma q v`: the source integrated, and
    /// the load. Integrated again only when the source changed.
    forcing: Vector,
    /// Whether the source changed since the forcing was integrated.
    forcing_stale: bool,
    work: Vector,
    /// The time derivative at the solution of a stage, for its fluxes.
    stage_rate: Vector,
    /// `u_t - shift u` of the last Jacobian: the time derivative of an implicit step of `TS` is
    /// affine in the solution (`u_t = shift u + rate` within a step, for `TSBDF` the
    /// derivative of its interpolating polynomial), so `shift u + rate` is the derivative at
    /// the solution of the last step.
    rate: Vector,
    /// The shift of the last Jacobian; `None` before the first, and after a new initial
    /// condition.
    rate_shift: Option<f64>,
    /// The integral of the solution, the limited fluxes, the source and the rates of the element
    /// terms over the steps.
    integral: Integral,
    /// The element terms ([`Problem::set_element_terms`]), if set.
    terms: Option<ElementTerms>,
    /// Their rates at the solution of a stage.
    stage_terms: Vec<f64>,
    /// The number of sinks set so far: each has its own generation, 1 and up.
    generations: u64,
    /// The sink of the element terms, `None` where it is zero everywhere; and the sink of the
    /// operators of the multigrid preconditioner, assembled with it at `built_shift`.
    sink: Option<Rc<Sink>>,
    built_sink: Option<Rc<Sink>>,
    /// The shift and the generation of the sink (0 for none) of the stage before (see
    /// [`Equation::jacobian`]).
    stage_before: Option<(f64, u64)>,
    /// Whether the preconditioner is to be set up at the next Jacobian, its matrices assembled
    /// ([`Problem::restore`]).
    setup_pending: bool,
    /// `m_j`, the lumped mass of the porosity: a global vector.
    lumped_mass: Vector,
    /// The source of the element terms, `sum_i release_i w_ij / V_i` of the free nodes (a
    /// global vector), part of the forcing; `None` where it is zero everywhere.
    release: Option<Rc<Vector>>,
    /// The amount the positivity of the solution added after the last step (mM*um^2).
    last_clamp: f64,
}

/// A step whose nonlinear solve did not converge (see [`Problem::step_to`]).
#[derive(Debug)]
struct Failure {
    /// The converged reason of the innermost solver which diverged.
    reason: String,
    /// Whether the solve was one of backward Euler.
    euler: bool,
}

/// The per element sink and source of a [`Problem`] ([`Problem::set_element_terms`]).
#[derive(Debug, Clone)]
struct ElementTerms {
    /// The cells of the exchange the terms were set with.
    cells: Rc<Cells>,
    /// Per cell: the sink rate (1/s) and the release (mM*um^2/s).
    kappa: Vec<f64>,
    release: Vec<f64>,
}

/// The lumped sink of the element terms on the levels of the multigrid.
#[derive(Debug)]
struct Sink {
    /// The generation ([`Equation::generations`]).
    generation: u64,
    /// This process's share of the diagonal on each level, coarse first (see
    /// [`Transport::set_sink`]).
    levels: Vec<Vec<f64>>,
    /// The diagonal on the finest level: a global vector.
    diagonal: Vector,
}

/// The limited antidiffusive fluxes of a [`Problem`] at a state, with the vectors they are
/// computed in.
#[derive(Debug)]
struct Afc {
    correction: Correction,
    device: Option<ConvexDevice>,
    /// PETSc object identity and modification state of the two device flux inputs.
    cached_inputs: Option<[(u64, i64); 2]>,
    /// The DM of the problem.
    dm: Dm,
    /// The local vector of the Dirichlet values and zeros.
    dirichlet: Vector,
    /// Local vectors: the state, its time derivative, and this process's share of the fluxes.
    u: Vector,
    u_t: Vector,
    fluxes: Vector,
    /// The state and time derivative (global vectors) of the fluxes, and whether they are of the
    /// bounds of the step before; `None` if the fluxes are not of the current bounds: the
    /// Jacobian of a Newton iteration, and the stage which ends the iterations, are at the state
    /// of the residual before them, whose fluxes they take.
    at_u: Vector,
    at_u_t: Vector,
    cached: Option<bool>,
}

impl Afc {
    /// The limited fluxes of the edges `edges` of the problem on `disc`, whose level without
    /// essential boundaries is `free`, with the Dirichlet values `dirichlet` (a local vector, zero
    /// elsewhere): limited by the convex limiter, on the threads of `parallel`.
    fn new(
        disc: &Discretization,
        free: &Discretization,
        edges: Arc<Edges>,
        dirichlet: Vector,
        parallel: &Parallel,
    ) -> Result<Afc> {
        let mut is_essential = vec![false; dirichlet.local_size()?];
        for (_, dofs) in disc.essential() {
            for &i in dofs {
                is_essential[i] = true;
            }
        }
        Ok(Afc {
            correction: Correction::new(edges, free, is_essential, Limiter::Convex, parallel)?,
            device: None,
            cached_inputs: None,
            dm: disc.dm().clone(),
            u: dirichlet.duplicate()?,
            u_t: disc.local_vector()?,
            fluxes: disc.local_vector()?,
            dirichlet,
            at_u: disc.global_vector()?,
            at_u_t: disc.global_vector()?,
            cached: None,
        })
    }

    /// Takes the bounds of the steps from the solution `u` (a global vector, without the
    /// essential dofs) at the start of a step. Collective.
    fn start_step(&mut self, u: &impl AsVec, restart: bool) -> Result<()> {
        self.cached = None;
        if let Some(device) = &mut self.device {
            device.changed_bounds();
        }
        self.u.set(0.0)?;
        self.u.axpy(1.0, &self.dirichlet)?;
        self.dm.global_to_local(u, &mut self.u)?;
        self.correction.start_step(&self.u, restart)
    }

    /// Takes the bounds of the next step afresh from the solution `u` (a global vector) at the
    /// end of a step ([`Correction::start_afresh`]). Collective.
    fn start_afresh(&mut self, u: &impl AsVec) -> Result<()> {
        self.cached = None;
        if let Some(device) = &mut self.device {
            device.changed_bounds();
        }
        self.u.set(0.0)?;
        self.u.axpy(1.0, &self.dirichlet)?;
        self.dm.global_to_local(u, &mut self.u)?;
        self.correction.start_afresh(&self.u)
    }

    /// Whether the fluxes of the last call of [`Afc::fluxes`] are those of the bounds of the step
    /// at the state `u`; then `self.u` holds `u` with its Dirichlet values.
    fn cached_at(&self, u: &impl AsVec) -> Result<bool> {
        let here = self.cached == Some(false) && same(u, &self.at_u)?;
        self.everywhere(here)
    }

    /// Whether `here` holds on every process. Collective.
    fn everywhere(&self, here: bool) -> Result<bool> {
        Ok(self.dm.comm().max_int((!here).into())? == 0)
    }

    /// This process's share of the limited fluxes at the solution `u` with the time derivative
    /// `u_t` (global vectors, without the essential dofs), a local vector (see
    /// [`Correction::fluxes`]); those of the last call if it was at the same state. Collective.
    fn fluxes(&mut self, u: &impl AsVec, u_t: &impl AsVec, step_before: bool) -> Result<&Vector> {
        // Decided on every process alike: the scatters below are collective.
        let use_device = self.device.is_some() && self.correction.limiter() == Limiter::Convex;
        let inputs = if use_device {
            Some([u.object_id_state()?, u_t.object_id_state()?])
        } else {
            None
        };
        let here = self.cached == Some(step_before)
            && if use_device {
                self.cached_inputs == inputs
            } else {
                same(u, &self.at_u)? && same(u_t, &self.at_u_t)?
            };
        if self.everywhere(here)? {
            return Ok(&self.fluxes);
        }
        self.u.set(0.0)?;
        self.u.axpy(1.0, &self.dirichlet)?;
        self.dm.global_to_local(u, &mut self.u)?;
        self.u_t.set(0.0)?;
        self.dm.global_to_local(u_t, &mut self.u_t)?;
        let Afc {
            correction,
            u: local,
            u_t: local_t,
            fluxes,
            ..
        } = self;
        if use_device {
            self.device.as_mut().expect("selected above").fluxes(
                correction,
                local,
                local_t,
                step_before,
                fluxes,
            )?;
        } else {
            fluxes.with_array_mut(|out| {
                out.fill(0.0);
                correction.fluxes(local, local_t, step_before, out)
            })??;
            self.at_u_t.copy_from(u_t)?;
        }
        // post_stage also checks equal states held by different vectors to retain its exact
        // BDF derivative. The device hot path only compares object identities and states.
        self.at_u.copy_from(u)?;
        self.cached_inputs = inputs;
        self.cached = Some(step_before);
        Ok(&self.fluxes)
    }

    /// The limited fluxes at `u` with `u_t` (see [`Afc::fluxes`]), summed over the processes,
    /// into `y`, a global vector without the essential dofs. Collective.
    fn assemble(&mut self, u: &impl AsVec, u_t: &impl AsVec, y: &mut Vector) -> Result<()> {
        self.fluxes(u, u_t, false)?;
        y.set(0.0)?;
        self.dm.local_to_global(&self.fluxes, InsertMode::Add, y)?;
        Ok(())
    }
}

impl Equation {
    fn residual(&mut self, u: &VecRef<'_>, u_t: &VecRef<'_>, f: &mut VecMut<'_>) -> Result<()> {
        // The steady terms of u with its Dirichlet values: of the dofs u holds, and of the
        // Dirichlet values.
        self.steady.mult(u, f)?;
        f.axpy(1.0, &self.lift)?;
        // The essential dofs are constant: u_t holds the others.
        self.work.pointwise_mult(&self.lumped_mass, u_t)?;
        f.axpy(1.0, &self.work)?;
        self.afc.get_mut().assemble(u, u_t, &mut self.work)?;
        f.axpy(-1.0, &self.work)?;
        if self.forcing_stale {
            for ((s, f), phi) in self
                .source
                .values_mut()
                .iter_mut()
                .zip(&self.f)
                .zip(&self.porosity)
            {
                *s = phi * f;
            }
            self.source.apply(&mut self.forcing)?;
            if let Some(load) = &self.load {
                self.forcing.axpy(1.0, load)?;
            }
            if let Some(release) = &self.release {
                self.forcing.axpy(1.0, &**release)?;
            }
            self.forcing_stale = false;
        }
        f.axpy(-1.0, &self.forcing)?;
        Ok(())
    }

    /// The Jacobian at `u` with `u_t` and the shift `shift`: the matrix of the Krylov method
    /// with the derivative of the limiter at `u`, at the first Newton iteration of a stage the
    /// multigrid preconditioner at the shift if it is to be built again, and the interval of the
    /// smoother of its finest level ([`Multigrid::bound_finest_smoother`]). Returns whether the
    /// preconditioner is to be set up again.
    fn jacobian(&mut self, u: &VecRef<'_>, u_t: &VecRef<'_>, shift: f64) -> Result<bool> {
        self.rate.set(0.0)?;
        self.rate.axpy(1.0, u_t)?;
        self.rate.axpy(-shift, u)?;
        self.rate_shift = Some(shift);
        self.jacobian.borrow_mut().shift = shift;
        let afc = self.afc.get_mut();
        afc.fluxes(u, u_t, false)?;
        let krylov = self.krylov.as_mut().expect("set by Problem::new");
        if let Some(device) = &mut afc.device
            && afc.correction.limiter() == Limiter::Convex
        {
            device.jacobian(&self.jacobian.borrow(), generation(&self.sink), krylov)?;
        } else {
            self.jacobian.borrow().reassemble_limited(
                krylov,
                afc.correction.linearization(),
                &self.parallel,
            )?;
        }
        if self.multigrid.is_none() {
            // The preconditioner the options chose, of the Jacobian.
            return Ok(true);
        }
        let setup = std::mem::take(&mut self.new_stage)
            && (self.build_for_stage(shift)? || std::mem::take(&mut self.setup_pending));
        // The interval of the smoother of the finest level, for this Jacobian.
        let krylov = self.krylov.as_ref().expect("set by Problem::new");
        let multigrid = self.multigrid.as_mut().expect("checked above");
        multigrid.bound_finest_smoother(krylov)?;
        Ok(setup)
    }

    /// At the first Newton iteration of a stage at the shift `shift`: builds the multigrid
    /// preconditioner again at the shift if the rule says so, and returns whether it did.
    fn build_for_stage(&mut self, shift: f64) -> Result<bool> {
        self.shifts.push(shift);
        let now = generation(&self.sink);
        let built = generation(&self.built_sink);
        // The changes are compared with the operator the preconditioner was built for, not with
        // that of the last stage, which would let small changes add up unseen.
        let changed = |before: f64| (shift - before).abs() > SHIFT_TOLERANCE * shift.abs();
        let range = PRECONDITIONER_RANGE * (1.0 + PRECONDITIONER_ROUNDING);
        let [low, high] = if now == 0 && built == 0 {
            let ratio = shift / self.built_shift;
            [ratio, ratio]
        } else {
            self.diagonal_ratios(shift)?
        };
        let near = 1.0 / range <= low && high <= range;
        let kept = self
            .stage_before
            .is_some_and(|(before, g)| !changed(before) && g == now);
        self.stage_before = Some((shift, now));
        // A shift two stages in a row have gets its own preconditioner; a sink which changed
        // (the coupling sets one per split step and pass) only once the diagonal moved beyond
        // SINK_RANGE.
        let close = 1.0 / SINK_RANGE <= low && high <= SINK_RANGE;
        let rebuild = !near || (kept && (changed(self.built_shift) || (now != built && !close)));
        if rebuild {
            let reasons = &mut self.build_reasons;
            let reason = if self.preconditioner_builds == 0 {
                &mut reasons.initial
            } else if !near {
                &mut reasons.out_of_range
            } else if changed(self.built_shift) {
                &mut reasons.repeated_shift
            } else {
                &mut reasons.sink
            };
            *reason += 1;
            let multigrid = self.multigrid.as_mut().expect("checked above");
            multigrid.set_shift(shift)?;
            self.built_shift = shift;
            self.built_sink = self.sink.clone();
            self.preconditioner_builds += 1;
        }
        Ok(rebuild)
    }

    /// The smallest and the largest ratio, over the free nodes of every process, of the diagonal
    /// terms of the Jacobian at the shift `shift`, `shift m_j + s_j` (the lumped mass `m` and
    /// the sink `s` of the element terms), to those of the preconditioner,
    /// `built_shift m_j + s_built_j`: for symmetric operators the eigenvalues of the
    /// preconditioned Jacobian lie between them and 1, so the preconditioner is kept while they
    /// are within [`PRECONDITIONER_RANGE`] (the rule of the shift alone, without a sink).
    /// Collective.
    fn diagonal_ratios(&self, shift: f64) -> Result<[f64; 2]> {
        fn diagonal(sink: &Option<Rc<Sink>>) -> Option<&Vector> {
            sink.as_ref().map(|s| &s.diagonal)
        }
        let (now, built) = (diagonal(&self.sink), diagonal(&self.built_sink));
        let ratios = |m: &[f64], s: Option<&[f64]>, b: Option<&[f64]>| {
            let mut extremes = [f64::INFINITY, f64::NEG_INFINITY];
            for (j, m) in m.iter().enumerate() {
                let (s, b) = (s.map_or(0.0, |s| s[j]), b.map_or(0.0, |b| b[j]));
                let r = (shift * m + s) / (self.built_shift * m + b);
                extremes = [extremes[0].min(r), extremes[1].max(r)];
            }
            extremes
        };
        let [low, high] = self.lumped_mass.with_array(|m| match (now, built) {
            (Some(s), Some(b)) => {
                s.with_array(|s| b.with_array(|b| ratios(m, Some(s), Some(b))))?
            }
            (Some(s), None) => s.with_array(|s| ratios(m, Some(s), None)),
            (None, Some(b)) => b.with_array(|b| ratios(m, None, Some(b))),
            (None, None) => Ok(ratios(m, None, None)),
        })??;
        let afc = self.afc.borrow();
        let comm = afc.dm.comm();
        Ok([-comm.max_real(-low)?, comm.max_real(high)?])
    }

    fn post_stage(&mut self, t: f64, y: &VecRef<'_>) -> Result<()> {
        self.new_stage = true;
        let shift = self.rate_shift.unwrap_or(f64::NAN);
        let afc = self.afc.get_mut();
        let stage_terms = &mut self.stage_terms;
        // The fluxes of the last residual, if it was at the solution (as when the Newton
        // iterations end with the evaluation of their last iterate), with the exact time
        // derivative of the step; else those of the time derivative at the stage, shift y + rate.
        if !afc.cached_at(y)? {
            self.stage_rate.copy_from(&self.rate)?;
            self.stage_rate.axpy(shift, y)?;
            afc.fluxes(y, &self.stage_rate, false)?;
        }
        // The solution with its Dirichlet values is in afc.u now.
        if let Some(terms) = &self.terms {
            stage_terms.resize(terms.cells.len() + terms.cells.tags.len(), 0.0);
            afc.u.with_array(|u| {
                terms
                    .cells
                    .rates(&terms.kappa, &terms.release, u, stage_terms)
            })?;
        }
        let integral = &mut self.integral;
        y.with_array(|y| integral.stage(t, y, &afc.fluxes, stage_terms, shift))?
    }
}

impl Implicit for Equation {
    fn residual(
        &mut self,
        _t: f64,
        u: &VecRef<'_>,
        u_t: &VecRef<'_>,
        f: &mut VecMut<'_>,
    ) -> petsc::Result<()> {
        Equation::residual(self, u, u_t, f).map_err(PdeError::into_petsc)
    }

    fn jacobian(
        &mut self,
        _t: f64,
        u: &VecRef<'_>,
        u_t: &VecRef<'_>,
        shift: f64,
    ) -> petsc::Result<bool> {
        Equation::jacobian(self, u, u_t, shift).map_err(PdeError::into_petsc)
    }

    fn post_stage(&mut self, t: f64, y: &VecRef<'_>) -> petsc::Result<()> {
        Equation::post_stage(self, t, y).map_err(PdeError::into_petsc)
    }
}

/// The generation of the sink `sink`: 0 for none.
fn generation(sink: &Option<Rc<Sink>>) -> u64 {
    sink.as_ref().map_or(0, |s| s.generation)
}

#[cfg(test)]
mod tests {
    use super::inflow_without_dirichlet;

    fn flows(values: &[(&str, f64)]) -> Vec<(String, f64)> {
        values.iter().map(|&(t, q)| (t.to_string(), q)).collect()
    }

    /// Rounding of either sign is no inflow; a flow above the threshold is, fixed or not.
    #[test]
    fn rounding_is_not_inflow() {
        let rounding = flows(&[
            ("left", 1.0),
            ("right", -1.0),
            ("top", 2e-12),
            ("bottom", -5e-12),
        ]);
        assert_eq!(inflow_without_dirichlet(&rounding, &["left"]), None);
        assert_eq!(inflow_without_dirichlet(&rounding, &[]), Some("left"));
        // Relative to the largest flow, whatever its scale.
        let scaled = flows(&[("left", 1e6), ("right", -1e6), ("top", 1e-5)]);
        assert_eq!(inflow_without_dirichlet(&scaled, &["left"]), None);
        // Above the threshold: inflow.
        let small = flows(&[("left", 1.0), ("right", -1.0), ("top", 1e-9)]);
        assert_eq!(inflow_without_dirichlet(&small, &["left"]), Some("top"));
        assert_eq!(inflow_without_dirichlet(&small, &["left", "top"]), None);
        // No flow at all: no inflow.
        let none = flows(&[("left", 0.0), ("right", 0.0)]);
        assert_eq!(inflow_without_dirichlet(&none, &[]), None);
    }
}
