//! Tests of geometric multigrid over the refinement hierarchy of a mesh: iterations which stay
//! bounded as the mesh is refined, and the preconditioner of [`Problem`] kept in step with the
//! shift of its time steps. nextest runs each test in its own process, so every test
//! initializes PETSc once. `parallel_on_2_processes` and `parallel_on_3_processes` run some of
//! them again under `mpiexec`.
//!
//! The problem: the steady problem of `spatial_order_p1` (`tests/verification.rs`),
//! `-d lap u + k u = f` with `f = (2 pi^2 d + k) sin(pi x) sin(pi y)`, here on
//! `tissue_small.msh` with zero Dirichlet values on all its boundary tags, and with the
//! coefficients of tissue: `d = 2000` um^2/s, `k = 0.1` 1/s.

mod common;

use std::cell::RefCell;
use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use ceed::{Ceed, DEFAULT_RESOURCE};
use contracts::{
    BoundarySpec, Coefficient, Condition, FieldSpec, LengthUnit, MeshSource, Phase, SCENE_VERSION,
    Scene, SolverOptions, TimeSpec, Units,
};
use maps::Maps;
use mesh::Mesh;
use pde::{
    Discretization, Inputs, Multigrid, PdeError, PointData, Problem, SharedOperator, SourceField,
    Terms, Transport, configure_multigrid,
};
use petsc::{Dm, Ksp, Matrix, Petsc, Vector};

use common::{CUBE_SIDES, unit_cube};

/// Diffusion dominates on these meshes (`k h^2 / d` at most 5e-3 for `h` at most 10 um), the
/// regime voxstrata runs in, where Jacobi alone needs more iterations on every refinement (137,
/// 269, 467, 780 at refinements 1 to 4). The values of `spatial_order_p1` (`d = 0.01`,
/// `k = 0.5`) are dominated by the mass term on `tissue_small` (`k h^2 / d` at least 19), where
/// Jacobi alone stays bounded and the test could not tell multigrid from Jacobi.
const D: f64 = 2000.0;
const K: f64 = 0.1;
/// `-d lap phi + k phi = LAMBDA phi` for `phi = sin(pi x) sin(pi y)`.
const LAMBDA: f64 = 2.0 * PI * PI * D + K;

/// The boundary tags of `tissue_small.msh`: the outer edge of the section and the walls of the
/// two vessels, all of its boundary.
const BOUNDARY: [&str; 2] = ["section_edge", "vessel_wall"];

fn tissue_small(p: &Petsc, refinements: u32) -> Mesh {
    let scene = Scene {
        version: SCENE_VERSION.to_string(),
        dimension: 2,
        units: Units {
            length: LengthUnit::Um,
        },
        mesh: MeshSource::Gmsh {
            path: fixture("tissue_small.msh"),
        },
        maps: Vec::new(),
        slide: None,
    };
    Mesh::load(p, &scene, refinements, &mut |_| {}).unwrap()
}

/// `tissue_small` refined twice before it is distributed, so that its coarse level is that of
/// twice refined `tissue_small`, then refined `refinements` times.
fn refined_tissue(p: &Petsc, refinements: u32) -> Mesh {
    let path = fixture("tissue_small.msh");
    let mut coarse = p
        .with_option("-dm_plex_gmsh_use_regions", Some("true"), || {
            Dm::plex_from_file(&p.comm(), &path, "mesh", true)
        })
        .unwrap();
    for _ in 0..2 {
        coarse = coarse.refine().unwrap();
    }
    Mesh::from_dm(p, coarse, refinements).unwrap()
}

fn fixture(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/meshes")
        .join(file)
}

/// The threads of the test: one.
fn parallel() -> parallel::Parallel {
    parallel::Parallel::new(1).unwrap()
}

fn ceed() -> Ceed {
    Ceed::new(DEFAULT_RESOURCE).unwrap()
}

fn phi([x, y, _]: [f64; 3]) -> f64 {
    (PI * x).sin() * (PI * y).sin()
}

/// The steady problem on `tissue_small` with the operator `shift M + d K + k M`, and CG
/// preconditioned by multigrid to `rtol = 1e-10`.
struct Steady {
    ksp: Ksp,
    multigrid: Multigrid,
    /// The operator of the finest level, the operator of `ksp`.
    a: Matrix,
    b: Vector,
    fine: Discretization,
    /// The operators of the levels, coarse first.
    levels: Vec<SharedOperator>,
}

impl Steady {
    fn new(p: &Petsc, refinements: u32, shift: f64) -> Steady {
        Steady::on(&tissue_small(p, refinements), shift)
    }

    /// The problem on `mesh`, the shift `shift`.
    fn on(mesh: &Mesh, shift: f64) -> Steady {
        Steady::with_boundary(mesh, &BOUNDARY, shift)
    }

    /// The problem on `mesh` with zero Dirichlet values on the tags `boundary`, the shift
    /// `shift`.
    fn with_boundary(mesh: &Mesh, boundary: &[&str], shift: f64) -> Steady {
        let ceed = ceed();
        let discs = Discretization::hierarchy(mesh, &ceed, 1, boundary).unwrap();
        let levels = operators(&discs, shift);
        let fine = discs.last().unwrap().clone();
        let mut a = fine.shell_matrix(levels.last().unwrap().clone()).unwrap();
        a.set_spd().unwrap();
        let mut source = SourceField::new(&fine).unwrap();
        let points = fine.quadrature_points().to_vec();
        for (f, &x) in source.values_mut().iter_mut().zip(&points) {
            *f = LAMBDA * phi(x);
        }
        let mut b = fine.global_vector().unwrap();
        source.apply(&mut b).unwrap();
        let mut ksp = Ksp::create(&fine.dm().comm()).unwrap();
        ksp.set_operators(&a, &a).unwrap();
        ksp.set_type("cg").unwrap();
        ksp.set_tolerances(Some(1e-10), None, Some(1000)).unwrap();
        let multigrid = configure_multigrid(&mut ksp, mesh, &levels, true).unwrap();
        Steady {
            ksp,
            multigrid,
            a,
            b,
            fine,
            levels,
        }
    }

    /// The solution, and the number of iterations to it.
    fn solve(&mut self) -> (Vector, usize) {
        let mut u = self.fine.global_vector().unwrap();
        self.ksp.solve(&self.b, &mut u).unwrap();
        let reason = self.ksp.converged_reason().unwrap();
        assert!(!reason.diverged(), "{reason}");
        (u, self.ksp.iterations().unwrap())
    }
}

/// The operators `shift M + D K + K M` on `discs`: the Jacobians of [`Transport`] with mass 1,
/// reaction `K` and diffusion `D` at every point.
fn operators(discs: &[Discretization], shift: f64) -> Vec<SharedOperator> {
    discs
        .iter()
        .map(|disc| {
            let n = disc.num_quadrature_points();
            let data = PointData::isotropic(disc, &vec![1.0; n], &vec![K; n], &vec![D; n]);
            let mut op = Transport::new(disc, Rc::new(data), Terms::Jacobian).unwrap();
            op.shift = shift;
            SharedOperator(Rc::new(RefCell::new(op)))
        })
        .collect()
}

/// The iterations of CG with multigrid at each of `refinements`, printed.
fn iterations(p: &Petsc, refinements: &[u32]) -> Vec<usize> {
    let counts: Vec<usize> = refinements
        .iter()
        .map(|&r| Steady::new(p, r, 0.0).solve().1)
        .collect();
    println!(
        "CG + multigrid on {} processes, refinements {refinements:?}: iterations {counts:?}",
        test_support::ranks()
    );
    counts
}

/// At most 20 iterations on the finest mesh, and at most 1.5 times those on the coarsest.
fn assert_bounded(counts: &[usize]) {
    let (first, last) = (counts[0], counts[counts.len() - 1]);
    assert!(last <= 20, "iterations {counts:?}");
    assert!(last as f64 <= 1.5 * first as f64, "iterations {counts:?}");
}

#[test]
fn iterations_bounded() {
    let p = Petsc::init(&[]).unwrap();
    assert_bounded(&iterations(&p, &[1, 2, 3, 4]));
}

/// [`iterations_bounded`] on tetrahedra: the unit cube of 2^3 cubes, refined once to three times,
/// with zero Dirichlet values on its sides.
#[test]
fn iterations_bounded_3d() {
    let p = Petsc::init(&[]).unwrap();
    let counts: Vec<usize> = [1, 2, 3]
        .into_iter()
        .map(|r| {
            Steady::with_boundary(&unit_cube(&p, 2, r), &CUBE_SIDES, 0.0)
                .solve()
                .1
        })
        .collect();
    println!(
        "CG + multigrid on the unit cube on {} processes, refinements [1, 2, 3]: iterations \
         {counts:?}",
        test_support::ranks()
    );
    assert_bounded(&counts);
}

/// A copy of the global vector `v` of `disc`.
fn copy(disc: &Discretization, v: &Vector) -> Vector {
    let mut c = disc.global_vector().unwrap();
    c.set(0.0).unwrap();
    c.axpy(1.0, v).unwrap();
    c
}

/// `|a - b| / |b|` for global vectors of `disc`.
fn relative_distance(disc: &Discretization, a: &Vector, b: &Vector) -> f64 {
    let mut d = copy(disc, a);
    d.axpy(-1.0, b).unwrap();
    d.norm2().unwrap() / b.norm2().unwrap()
}

/// The shift of [`refreshed_preconditioner_matches_a_new_one`]: `shift h^2 / d` about 1 on the
/// coarse level (`h` about 10 um), so the coarse operator changes much.
const SHIFT: f64 = 20.0;

#[test]
fn refreshed_preconditioner_matches_a_new_one() {
    // GAMG keeps its interpolation when its matrix changes, by default: here it builds it
    // again, as for a new matrix.
    let p = Petsc::init(&["-mg_coarse_pc_gamg_reuse_interpolation", "false"]).unwrap();
    let mut steady = Steady::new(&p, 2, 0.0);
    steady.solve();
    // The shift changes on every level; the operator of the solver is marked changed.
    steady.multigrid.set_shift(SHIFT).unwrap();
    steady.a.mark_changed().unwrap();
    let mut fresh = Steady::new(&p, 2, SHIFT);
    let (refreshed_u, refreshed_iterations) = steady.solve();
    let (fresh_u, fresh_iterations) = fresh.solve();
    println!("iterations: refreshed {refreshed_iterations}, new {fresh_iterations}");
    assert_eq!(refreshed_iterations, fresh_iterations);
    let distance = relative_distance(&steady.fine, &refreshed_u, &fresh_u);
    assert!(distance < 1e-14, "{distance}");
    // One application of each preconditioner (a V-cycle): the same.
    for s in [&mut steady, &mut fresh] {
        s.ksp.set_type("preonly").unwrap();
    }
    let (refreshed_v, _) = steady.solve();
    let (fresh_v, _) = fresh.solve();
    let distance = relative_distance(&steady.fine, &refreshed_v, &fresh_v);
    assert!(distance < 1e-14, "{distance}");
}

/// Where the matrix of the preconditioner of the solver is the finest assembled level and the
/// operator of the solver another one (in a [`Problem`]: the Jacobian of the Newton iterations,
/// assembled again at each), `PCMG` gives the smoother of the finest level the operators of the
/// solver, and Chebyshev would estimate its interval again at every change of the operator.
/// [`Multigrid::bound_finest_smoother`] sets the interval from a bound instead: the estimator is
/// gone, and the solve converges as with the estimate.
#[test]
fn bound_replaces_the_estimate_of_the_finest_smoother() {
    let p = Petsc::init(&[]).unwrap();
    let solve = |bound: bool| {
        let mut steady = Steady::new(&p, 2, SHIFT);
        // The operator of the solver assembled: a matrix of its own, as the Jacobian.
        steady.a = steady.levels.last().unwrap().0.borrow().assemble().unwrap();
        steady.ksp.set_type("gmres").unwrap();
        steady
            .ksp
            .set_operators(&steady.a, steady.multigrid.finest())
            .unwrap();
        if bound {
            steady.multigrid.bound_finest_smoother(&steady.a).unwrap();
        }
        let (u, iterations) = steady.solve();
        let pc = steady.ksp.pc().unwrap();
        let smoother = pc.mg_smoother(pc.mg_levels().unwrap() - 1).unwrap();
        assert_eq!(
            smoother.operators_raw().unwrap(),
            Some([steady.a.as_raw(), steady.multigrid.finest().as_raw()])
        );
        let estimator = smoother.chebyshev_est_eig_ksp().unwrap();
        assert_eq!(estimator.is_some(), !bound);
        (steady, u, iterations)
    };
    let (steady, estimated, estimated_iterations) = solve(false);
    let (_, bounded, bounded_iterations) = solve(true);
    println!("iterations: estimated {estimated_iterations}, bounded {bounded_iterations}");
    assert!(relative_distance(&steady.fine, &bounded, &estimated) < 1e-8);
    assert!(
        bounded_iterations <= estimated_iterations + 2,
        "{bounded_iterations} {estimated_iterations}"
    );
}

/// A zero on the diagonal of the finest assembled level leaves the bound without a value: an
/// error, not an infinite interval (here an operator without diffusion, reaction or shift).
#[test]
fn zero_diagonal_is_error() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = tissue_small(&p, 1);
    let discs = Discretization::hierarchy(&mesh, &ceed(), 1, &BOUNDARY).unwrap();
    let levels: Vec<SharedOperator> = discs
        .iter()
        .map(|disc| {
            let n = disc.num_quadrature_points();
            let zero = vec![0.0; n];
            let data = PointData::isotropic(disc, &vec![1.0; n], &zero, &zero);
            let op = Transport::new(disc, Rc::new(data), Terms::Jacobian).unwrap();
            SharedOperator(Rc::new(RefCell::new(op)))
        })
        .collect();
    let a = levels.last().unwrap().0.borrow().assemble().unwrap();
    let mut ksp = Ksp::create(&discs[1].dm().comm()).unwrap();
    ksp.set_operators(&a, &a).unwrap();
    let mut multigrid = configure_multigrid(&mut ksp, &mesh, &levels, true).unwrap();
    let e = multigrid.bound_finest_smoother(&a).unwrap_err();
    assert!(matches!(e, PdeError::ZeroDiagonal), "{e}");
}

#[test]
fn one_level_is_the_coarse_solve() {
    let p = Petsc::init(&[]).unwrap();
    let mut steady = Steady::new(&p, 0, 0.0);
    let (_, iterations) = steady.solve();
    let pc = steady.ksp.pc().unwrap();
    assert_eq!(pc.type_name().unwrap(), "mg");
    assert_eq!(pc.mg_levels().unwrap(), 1);
    let coarse = pc.mg_smoother(0).unwrap();
    assert_eq!(coarse.pc().unwrap().options_prefix().unwrap(), "mg_coarse_");
    if p.comm().size() == 1 {
        // LU: a direct solve.
        assert_eq!(coarse.pc().unwrap().type_name().unwrap(), "lu");
        assert_eq!(iterations, 1);
    } else {
        // Algebraic multigrid alone.
        assert_eq!(coarse.pc().unwrap().type_name().unwrap(), "gamg");
        assert!(iterations <= 20, "{iterations}");
    }
}

/// The coarse solve is LU on one process; on several, algebraic multigrid, which coarsens until
/// a level has at most `COARSE_EQUATIONS` (5000) equations. The coarse level here is
/// `tissue_small` refined twice before it is distributed (7,515 equations, above 5000), and
/// one aggregation step leaves it above 50 (PETSc's default limit, which would coarsen further)
/// and below 5000: two levels, the coarser solved directly.
#[test]
fn coarse_solve_by_process_count() {
    let p = Petsc::init(&[]).unwrap();
    let mut steady = Steady::on(&refined_tissue(&p, 1), 0.0);
    steady.solve();
    let coarse = steady.ksp.pc().unwrap().mg_smoother(0).unwrap();
    let coarse_pc = coarse.pc().unwrap();
    if p.comm().size() == 1 {
        assert_eq!(coarse_pc.type_name().unwrap(), "lu");
    } else {
        // The equations of the coarse level: those of the mesh without its refinement.
        let equations = Steady::on(&refined_tissue(&p, 0), 0.0).b.size().unwrap();
        assert!(equations > 5000, "{equations}");
        assert_eq!(coarse_pc.type_name().unwrap(), "gamg");
        assert_eq!(coarse_pc.mg_levels().unwrap(), 2, "{equations} equations");
    }
}

#[test]
fn levels_must_be_a_hierarchy() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = tissue_small(&p, 1);
    let ceed = ceed();
    let mut ksp = Ksp::create(&p.comm()).unwrap();
    // One operator for two levels, on level 1: the first is not on level 0.
    let discs = Discretization::hierarchy(&mesh, &ceed, 1, &BOUNDARY).unwrap();
    let e = configure_multigrid(&mut ksp, &mesh, &operators(&discs[1..], 0.0), true).unwrap_err();
    assert!(matches!(e, PdeError::NotHierarchy(_)), "{e}");
    assert!(
        e.to_string()
            .contains("the first of 1 operators is not on level 0 of the mesh"),
        "{e}"
    );
    // Discretizations of each level, not linked.
    let discs: Vec<Discretization> = (0..2)
        .map(|level| Discretization::with_essential(&mesh, level, &ceed, 1, &BOUNDARY).unwrap())
        .collect();
    let e = configure_multigrid(&mut ksp, &mesh, &operators(&discs, 0.0), true).unwrap_err();
    assert!(matches!(e, PdeError::NotHierarchy(_)), "{e}");
    assert!(e.to_string().contains("level 0"), "{e}");
}

#[test]
fn last_level_must_be_the_operator_of_the_solver() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = tissue_small(&p, 1);
    let ceed = ceed();
    let discs = Discretization::hierarchy(&mesh, &ceed, 1, &BOUNDARY).unwrap();
    let levels = operators(&discs, 0.0);
    let fine = discs[1].shell_matrix(levels[1].clone()).unwrap();
    let mut ksp = Ksp::create(&p.comm()).unwrap();
    ksp.set_operators(&fine, &fine).unwrap();
    // The operators of level 0 only, for a solver on level 1.
    let e = configure_multigrid(&mut ksp, &mesh, &levels[..1], true).unwrap_err();
    assert!(matches!(e, PdeError::NotHierarchy(_)), "{e}");
    assert!(
        e.to_string().contains("the last of 1 operators (level 0"),
        "{e}"
    );
    // All levels: the sizes agree.
    configure_multigrid(&mut ksp, &mesh, &levels, true).unwrap();
    // The operators of level 0 for a solver on level 0.
    let coarse = discs[0].shell_matrix(levels[0].clone()).unwrap();
    let mut ksp = Ksp::create(&p.comm()).unwrap();
    ksp.set_operators(&coarse, &coarse).unwrap();
    configure_multigrid(&mut ksp, &mesh, &levels[..1], true).unwrap();
}

/// A nonsymmetric hierarchy (advection) estimates the intervals of its smoothers with GMRES and
/// leaves the operators unmarked.
#[test]
fn nonsymmetric_levels_estimate_with_gmres() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = tissue_small(&p, 1);
    let ceed = ceed();
    let discs = Discretization::hierarchy(&mesh, &ceed, 1, &BOUNDARY).unwrap();
    let levels = operators(&discs, 1.0);
    let fine = discs[1].shell_matrix(levels[1].clone()).unwrap();
    let mut ksp = Ksp::create(&p.comm()).unwrap();
    ksp.set_operators(&fine, &fine).unwrap();
    ksp.set_type("gmres").unwrap();
    configure_multigrid(&mut ksp, &mesh, &levels, false).unwrap();
    let smoother = ksp.pc().unwrap().mg_smoother(1).unwrap();
    let estimator = smoother.chebyshev_est_eig_ksp().unwrap().unwrap();
    assert_eq!(estimator.type_name().unwrap(), "gmres");
    let mut ksp = Ksp::create(&p.comm()).unwrap();
    ksp.set_operators(&fine, &fine).unwrap();
    configure_multigrid(&mut ksp, &mesh, &levels, true).unwrap();
    let smoother = ksp.pc().unwrap().mg_smoother(1).unwrap();
    let estimator = smoother.chebyshev_est_eig_ksp().unwrap().unwrap();
    assert_eq!(estimator.type_name().unwrap(), "cg");
}

/// The inputs of a [`Problem`] of constant coefficients: no maps.
fn no_maps() -> Inputs<'static> {
    static NONE: std::sync::LazyLock<Maps> = std::sync::LazyLock::new(Maps::default);
    Inputs {
        maps: &NONE,
        flow: None,
    }
}

/// A field on `tissue_small` as in a study of oxygen: `d = D`, `k = K`, a fixed value on the
/// vessel walls, no flux through the edge of the section.
fn tissue_field() -> FieldSpec {
    FieldSpec {
        id: "u".to_string(),
        diffusion: Coefficient::Constant(D),
        decay: Coefficient::Constant(K),
        source: Coefficient::Constant(0.0),
        porosity: Coefficient::Constant(1.0),
        phase: Phase::Blood,
        advection: false,
        initial: 0.0,
        boundaries: vec![BoundarySpec {
            tag: "vessel_wall".to_string(),
            condition: Condition::Dirichlet { value: 0.1 },
        }],
    }
}

/// The solution at the times `times` and the linear iterations of all steps, stepped as `time`
/// says on `tissue_small` at 1 refinement, with the options `options` and the solves to
/// `rtol = 1e-12`.
fn run(
    p: &Petsc,
    time: &TimeSpec,
    times: &[f64],
    options: &str,
) -> (Discretization, Vec<Vector>, usize) {
    let mesh = tissue_small(p, 1);
    let options = format!("-ksp_rtol 1e-12 {options}");
    let mut problem = Problem::new(
        &mesh,
        &tissue_field(),
        time,
        &ceed(),
        &parallel(),
        &SolverOptions::with_petsc_options(options),
        &no_maps(),
    )
    .unwrap();
    let solutions = times
        .iter()
        .map(|&t| {
            problem.step_to(t).unwrap();
            assert_eq!(problem.time(), t);
            copy(problem.discretization(), problem.solution())
        })
        .collect();
    let disc = problem.discretization().clone();
    (disc, solutions, problem.linear_iterations().unwrap())
}

/// Multigrid (the default) against Jacobi, in runs whose steps change size.
fn assert_matches_jacobi(time: TimeSpec, times: &[f64]) {
    let p = Petsc::init(&[]).unwrap();
    let (disc, multigrid, multigrid_iterations) = run(&p, &time, times, "");
    let (_, jacobi, jacobi_iterations) = run(&p, &time, times, "-pc_type jacobi");
    println!("linear iterations: multigrid {multigrid_iterations}, Jacobi {jacobi_iterations}");
    for ((m, j), t) in multigrid.iter().zip(&jacobi).zip(times) {
        let distance = relative_distance(&disc, m, j);
        assert!(distance < 1e-8, "t = {t}: {distance}");
    }
    // The default is multigrid, which needs fewer iterations once the steps are long enough
    // for diffusion to dominate (short steps are dominated by the mass matrix, where Jacobi
    // alone does well).
    assert!(
        2 * multigrid_iterations < jacobi_iterations,
        "{multigrid_iterations} {jacobi_iterations}"
    );
}

#[test]
fn problem_matches_jacobi_after_step_changes() {
    // Steps of 0.3 s shortened to end at 0.5 s, then 0.3 s again: the shift changes.
    let time = TimeSpec {
        end: 2.0,
        dt: 0.3,
        adaptive: false,
        outputs: Vec::new(),
    };
    assert_matches_jacobi(time, &[0.5, 2.0]);
}

#[test]
fn adaptive_problem_matches_jacobi() {
    let time = TimeSpec {
        end: 2.0,
        dt: 0.01,
        adaptive: true,
        outputs: Vec::new(),
    };
    assert_matches_jacobi(time, &[0.2, 0.5]);
}

/// A solver inside the multigrid preconditioner of a time step which fails in the middle of a
/// V-cycle (here the coarse solver, diverging on its first application) makes the time
/// integration fail, and the problem can be dropped: with `-ksp_error_if_not_converged` PETSc
/// returns the error without restoring the state of the preconditioner, so destroying the `TS`
/// (with its `KSP`) ended in a segmentation fault, or with PETSc's debugging checks in `Object
/// already free`. Without it (the default) the preconditioner reports its failure, the steps
/// are taken again and fail too, and the error names it.
#[test]
fn inner_solve_failure_is_error() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = tissue_small(&p, 1);
    let time = TimeSpec {
        end: 1.0,
        dt: 0.1,
        adaptive: false,
        outputs: Vec::new(),
    };
    let options = "-mg_coarse_ksp_type richardson -mg_coarse_ksp_richardson_scale 1000 \
                   -mg_coarse_ksp_divtol 10 -mg_coarse_ksp_max_it 5 -mg_coarse_pc_type none";
    for (errors, expected) in [
        (" -ksp_error_if_not_converged", "inner solve"),
        ("", "KSP DIVERGED_PC_FAILED"),
    ] {
        let mut problem = Problem::new(
            &mesh,
            &tissue_field(),
            &time,
            &ceed(),
            &parallel(),
            &SolverOptions::with_petsc_options(format!("{options}{errors}")),
            &no_maps(),
        )
        .unwrap();
        let e = problem.step_to(0.1).unwrap_err();
        assert!(matches!(e, PdeError::Diverged { .. }), "{e}");
        assert!(e.to_string().contains(expected), "{e}");
        drop(problem);
    }
}

/// The results of this process in [`two_processes_match_one`]: the L2 norm and the total mass
/// of the solution, for the runs on two processes.
const REFERENCE: &str = "VOXSTRATA_TEST_REFERENCE";

/// The L2 norm and the total mass of the solution of the tissue field at t = 2 s, after 4 BDF2
/// steps on `tissue_small` at 2 refinements, with the default options of [`Problem`].
fn tissue_results(p: &Petsc) -> [f64; 2] {
    let mesh = tissue_small(p, 2);
    let time = TimeSpec {
        end: 2.0,
        dt: 0.5,
        adaptive: false,
        outputs: Vec::new(),
    };
    let mut problem = Problem::new(
        &mesh,
        &tissue_field(),
        &time,
        &ceed(),
        &parallel(),
        &SolverOptions::default(),
        &no_maps(),
    )
    .unwrap();
    problem.step_to(2.0).unwrap();
    assert_eq!(problem.steps().unwrap(), 4);
    [
        problem.l2_error(|_, _| 0.0).unwrap(),
        problem.total_mass().unwrap(),
    ]
}

/// The results of a [`Problem`] on two processes match those on one up to the tolerance of the
/// linear solves: multigrid depends on the partition. Run alone, the test computes the results
/// on one process and starts itself on two with them (in [`REFERENCE`]) to compare.
#[test]
fn two_processes_match_one() {
    let p = Petsc::init(&[]).unwrap();
    let results = tissue_results(&p);
    match std::env::var(REFERENCE) {
        Err(_) => {
            assert_eq!(test_support::ranks(), 1);
            // MPI is finalized before mpiexec starts.
            drop(p);
            let reference = format!("{:e} {:e}", results[0], results[1]);
            println!("on one process: L2 norm and total mass {reference}");
            test_support::parallel_with_env(
                2,
                &["two_processes_match_one"],
                &[(REFERENCE, &reference)],
            );
        }
        Ok(reference) => {
            let reference: Vec<f64> = reference.split(' ').map(|v| v.parse().unwrap()).collect();
            for (name, (r, one)) in ["L2 norm", "total mass"]
                .iter()
                .zip(results.iter().zip(&reference))
            {
                let difference = ((r - one) / one).abs();
                println!(
                    "{name} on {} processes: {r:e}, on one: {one:e}, relative difference \
                     {difference:e}",
                    test_support::ranks()
                );
                assert!(difference <= 1e-8, "{name}: {r} against {one}");
            }
        }
    }
}

/// The environment variable of the file of [`lobule_file`] in the runs of
/// [`threaded_mat_mult_equals_petsc`].
const LOBULE: &str = "VOXSTRATA_TEST_LOBULE_MESH";

/// The file of the mesh of the generated lobule of the studies `spt*`
/// (`testdata/studies/lobules/scene.json`) as the mesher makes it: written once by the test which
/// starts the runs of [`threaded_mat_mult_equals_petsc`] (meshing takes most of a run in a debug
/// build), under a name of its process (two invocations of the test may share the target
/// directory), and read by each run, which finds it in [`LOBULE`].
fn lobule_file() -> PathBuf {
    std::env::var_os(LOBULE).map_or_else(
        || {
            Path::new(env!("CARGO_TARGET_TMPDIR"))
                .join(format!("multigrid_lobule-{}.mesh.json", std::process::id()))
        },
        PathBuf::from,
    )
}

/// Meshes the lobule into `file`. Collective (one process).
fn write_lobule(file: &Path) {
    let p = Petsc::init(&[]).unwrap();
    let scene =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/lobules/scene.json");
    let (generated, _) = mesh::mesh_serial(&p, &Scene::load(scene).unwrap(), &mut |_| {}).unwrap();
    std::fs::write(file, serde_json::to_vec(&generated).unwrap()).unwrap();
}

/// A file removed when it is dropped, also in a panic.
struct Removed(PathBuf);

impl Drop for Removed {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The lobule of [`lobule_file`], refined once: two levels, 3,000 and 12,000 unknowns. Collective.
fn lobule(p: &Petsc) -> Mesh {
    let generated: Option<mesher::GeneratedMesh> = (p.comm().rank() == 0)
        .then(|| serde_json::from_slice(&std::fs::read(lobule_file()).unwrap()).unwrap());
    Mesh::from_generated(p, generated.as_ref(), 1).unwrap()
}

/// A random number in `[0, 1)` from the state `x` (xorshift), the same on every platform.
fn random(x: &mut u64) -> f64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    (*x >> 11) as f64 / (1u64 << 53) as f64
}

/// The bits of the entries of `v` on this process.
fn bits(v: &Vector) -> Vec<u64> {
    v.with_array(|v| v.iter().map(|v| v.to_bits()).collect())
        .unwrap()
}

/// The `MATSEQAIJ` matrices of the AIJ matrix `a`: itself on one process, its diagonal and
/// off-diagonal blocks on several.
fn seq_blocks(a: &Matrix, ranks: usize) -> Vec<petsc::sys::Mat> {
    if ranks == 1 {
        return vec![a.as_raw()];
    }
    let (mut diagonal, mut off) = (std::ptr::null_mut(), std::ptr::null_mut());
    // SAFETY: an MPIAIJ matrix; its blocks live as long as it.
    let ierr = unsafe {
        petsc::sys::MatMPIAIJGetSeqAIJ(a.as_raw(), &mut diagonal, &mut off, std::ptr::null_mut())
    };
    assert_eq!(ierr, 0);
    vec![diagonal, off]
}

/// `MatMult` and `MatMultAdd` of the assembled levels of the multigrid of advection, diffusion and
/// reaction on the generated lobule ([`lobule`]), on the threads (`Multigrid::set_mult`),
/// against PETSc's own kernel of the same matrices assembled again, with inodes as PETSc takes
/// them and without (`MAT_USE_INODES` false, `-mat_no_inode`): equal bit for bit, on 1 and 3
/// threads of 1 process and on 1 and 2 threads of each of 2 processes. PETSc's kernel there is
/// its plain loop over the entries of a row (`MatMult_SeqAIJ`): it finds no inodes in these
/// matrices (each block counts 0), and MPIAIJ calls the operations of its blocks (each product
/// is answered by the multiply of `set_mult`, once per block).
#[test]
fn threaded_mat_mult_equals_petsc() {
    const NAME: &str = "threaded_mat_mult_equals_petsc";
    // Not a run of it: the mesh for the runs, PETSc finalized before they start.
    let file = lobule_file();
    let _mesh = std::env::var_os(test_support::TEST_THREADS)
        .is_none()
        .then(|| {
            write_lobule(&file);
            Removed(file.clone())
        });
    let env = [(LOBULE, file.to_str().expect("a path in UTF-8"))];
    for (ranks, threads) in [(1, &[1, 3][..]), (2, &[1, 2][..])] {
        let Some(runs) = test_support::on_threads_with_env(ranks, threads, NAME, &env, || {
            let p = Petsc::init(&[]).unwrap();
            let parallel = parallel::Parallel::new(test_support::threads()).unwrap();
            let ranks = p.comm().size();
            let mesh = lobule(&p);
            let ceed = ceed();
            let discs = Discretization::hierarchy(&mesh, &ceed, 1, &["portal_wall"]).unwrap();
            let levels: Vec<SharedOperator> = discs
                .iter()
                .map(|disc| {
                    let n = disc.num_quadrature_points();
                    let data = PointData::isotropic(disc, &vec![1.0; n], &vec![K; n], &vec![D; n])
                        .with_velocity(vec![[300.0, -200.0, 0.0]; n]);
                    let mut op =
                        Transport::low_order(disc, Rc::new(data), Terms::Jacobian).unwrap();
                    op.shift = 0.37;
                    SharedOperator(Rc::new(RefCell::new(op)))
                })
                .collect();
            let fine = discs.last().unwrap();
            let a = fine.shell_matrix(levels.last().unwrap().clone()).unwrap();
            let mut ksp = Ksp::create(&fine.dm().comm()).unwrap();
            ksp.set_operators(&a, &a).unwrap();
            let mut multigrid = configure_multigrid(&mut ksp, &mesh, &levels, false).unwrap();
            multigrid.set_mult(&parallel).unwrap();
            let mut results = Vec::new();
            let mut state = 0x9e37_79b9_7f4a_7c15 + p.comm().rank() as u64;
            for (level, (threaded, op)) in multigrid.assembled().iter().zip(&levels).enumerate() {
                let disc = &discs[level];
                let random_vector = |state: &mut u64| {
                    let mut v = disc.global_vector().unwrap();
                    v.with_array_mut(|v| v.iter_mut().for_each(|v| *v = random(state) - 0.5))
                        .unwrap();
                    v
                };
                let (x, y) = (random_vector(&mut state), random_vector(&mut state));
                let products = |a: &Matrix| {
                    let mut product = disc.global_vector().unwrap();
                    a.mult(&x, &mut product).unwrap();
                    let mut sum = disc.global_vector().unwrap();
                    a.mult_add(&x, &y, &mut sum).unwrap();
                    [bits(&product), bits(&sum)]
                };
                let before = petsc::threaded_mults();
                let ours = products(threaded);
                let mut after = petsc::threaded_mults();
                // MatMult and MatMultAdd, each of every block.
                let blocks = seq_blocks(threaded, ranks).len();
                assert_eq!(after.calls - before.calls, 2 * blocks, "level {level}");
                if parallel.threads() > 1 && level == 1 {
                    // The owner is a thread of the pool and takes blocks too: it may run all of
                    // a product before another thread wakes (on a busy machine), so the products
                    // are repeated until another thread took part on every process (the
                    // products are collective: every process repeats them alike).
                    let mut took_part = after.blocks_off_owner > before.blocks_off_owner;
                    for _ in 0..1000 {
                        if p.comm()
                            .max_int(petsc::sys::PetscInt::from(!took_part))
                            .unwrap()
                            == 0
                        {
                            break;
                        }
                        let before = petsc::threaded_mults().blocks_off_owner;
                        products(threaded);
                        took_part |= petsc::threaded_mults().blocks_off_owner > before;
                    }
                    after = petsc::threaded_mults();
                    assert!(took_part, "{after:?}");
                }
                let mut own = op.0.borrow().assemble().unwrap();
                let petsc_kernel = products(&own);
                for block in seq_blocks(&own, ranks) {
                    let mut nodes = -1;
                    // SAFETY: a valid AIJ matrix, assembled and multiplied.
                    let ierr = unsafe {
                        petsc::sys::MatInodeGetInodeSizes(
                            block,
                            &mut nodes,
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                        )
                    };
                    assert_eq!((ierr, nodes), (0, 0), "inodes of level {level}");
                    // SAFETY: as above.
                    let ierr = unsafe {
                        petsc::sys::MatSetOption(block, petsc::sys::MAT_USE_INODES, false)
                    };
                    assert_eq!(ierr, 0);
                }
                own.mark_changed().unwrap();
                let no_inodes = products(&own);
                assert_eq!(petsc::threaded_mults(), after, "PETSc's own multiply");
                for (k, name) in ["MatMult", "MatMultAdd"].iter().enumerate() {
                    assert!(ours[k] == petsc_kernel[k], "{name} of level {level}");
                    assert!(no_inodes[k] == petsc_kernel[k], "{name} without inodes");
                }
                results.extend(ours.concat());
            }
            // The results of process 0, for the runs on more threads.
            (p.comm().rank() == 0).then(|| results.iter().flat_map(|b| b.to_le_bytes()).collect())
        }) else {
            return;
        };
        for (run, threads) in runs.iter().zip(threads).skip(1) {
            assert!(
                *run == runs[0],
                "{ranks} processes, {threads} threads against 1"
            );
        }
    }
}

/// A step of a problem on 3 threads in a debug build: the threads of the pool run blocks of the
/// multiply (and the limiter's and the reassembly's loops beside it), PETSc calls the vector
/// operations of the problem (`pde::install_vec_ops`), and none of them calls PETSc: the
/// wrappers check their thread in debug builds (`petsc::owner_thread_check`) and would end the
/// step with a panic.
#[cfg(debug_assertions)]
#[test]
fn threaded_step_keeps_petsc_on_owner() {
    test_support::on_threads(1, &[3], "threaded_step_keeps_petsc_on_owner", || {
        let p = Petsc::init(&[]).unwrap();
        let parallel = parallel::Parallel::new(test_support::threads()).unwrap();
        assert_eq!(parallel.threads(), 3);
        let mesh = tissue_small(&p, 3);
        let time = TimeSpec {
            end: 1.0,
            dt: 0.5,
            adaptive: false,
            outputs: Vec::new(),
        };
        let mut problem = Problem::new(
            &mesh,
            &tissue_field(),
            &time,
            &ceed(),
            &parallel,
            &SolverOptions::default(),
            &no_maps(),
        )
        .unwrap();
        let before = petsc::threaded_mults();
        let vec_ops = petsc::threaded_vec_ops();
        problem.step_to(1.0).unwrap();
        assert_eq!(problem.steps().unwrap(), 2);
        assert!(
            petsc::threaded_vec_ops() > vec_ops,
            "the vector operations of the problem"
        );
        let after = petsc::threaded_mults();
        assert!(after.calls > before.calls, "{after:?}");
        assert!(
            after.blocks_off_owner > before.blocks_off_owner,
            "{after:?}"
        );
        Some(Vec::new())
    });
}

/// The tests `parallel_on_*_processes` run on several processes: multigrid on a distributed
/// mesh hierarchy, with the coarse level solved by algebraic multigrid.
const PARALLEL_TESTS: [&str; 7] = [
    "mpi_world_has_the_expected_size",
    "iterations_bounded",
    "refreshed_preconditioner_matches_a_new_one",
    "one_level_is_the_coarse_solve",
    "coarse_solve_by_process_count",
    "problem_matches_jacobi_after_step_changes",
    "adaptive_problem_matches_jacobi",
];

#[test]
fn mpi_world_has_the_expected_size() {
    let p = Petsc::init(&[]).unwrap();
    assert_eq!(p.comm().size(), test_support::ranks());
}

#[test]
fn parallel_on_2_processes() {
    test_support::parallel(2, &PARALLEL_TESTS);
}

#[test]
fn parallel_on_3_processes() {
    test_support::parallel(3, &PARALLEL_TESTS);
}
