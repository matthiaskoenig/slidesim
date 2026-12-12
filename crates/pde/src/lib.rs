//! P1 finite elements on DMPlex meshes, with matrix-free libCEED operators.
//!
//! A [`Discretization`] puts a P1 `PetscFE` on one level of a [`mesh::Mesh`] and builds the
//! libCEED objects of it, as Ratel and HONEE do: element restrictions from
//! `DMPlexGetLocalOffsets`, bases from the `PetscFE` tabulation, and the quadrature geometry
//! (`w det J`, `J^-1`) stored per quadrature point. Essential (Dirichlet) boundaries are
//! constraints of its section: global vectors leave their dofs out. Its operators work on
//! PETSc vectors, with libCEED viewing the arrays of local vectors in place:
//! - [`Transport`]: mass, advection and tensor diffusion with coefficients given at the
//!   quadrature points ([`PointData`]) and the reaction lumped, in the Galerkin form or the
//!   low-order form of algebraic flux correction, as a [`petsc::ShellOperator`], with its diagonal
//!   and its assembled matrix;
//! - [`SourceField`]: values at the quadrature points, integrated against the test functions.
//!
//! Coefficients of a study, numbers or tables over maps, become values at the quadrature points
//! of a discretization through [`coefficient_values`].
//!
//! [`configure_multigrid`] makes a linear solver geometric multigrid over the levels of the mesh
//! ([`Discretization::hierarchy`]), with the operator discretized again on every level.
//!
//! A [`Problem`] steps one field of a study in time (BDF2, PETSc `TS`) on the finest level,
//! preconditioned by that multigrid, with the coefficients of the field (and its porosity) at
//! the quadrature points of every level: diffusion and reaction, and advection by the velocity
//! of a [`Flow`], by algebraic flux correction (monolithic convex limiting: no new extrema, no
//! negative values). Its [`MassBalance`] comes from its discrete equations: at
//! the end of a step, or over an interval of steps with the terms integrated by the weights of
//! the BDF steps, the changes between steps (the exchange with cells) included.
//!
//! An [`Exchange`] couples the field of a [`Problem`] to cell models on the coarse elements of the
//! mesh: the means of the field over the elements, and the changes of the cell models given back
//! to the field, conserving its amount of substance ([`Problem::modify`], which books the
//! exchange and the resupply of the Dirichlet values in the mass balance).
//!
//! A [`Flow`] solves the steady Darcy perfusion of a study once: the pressure with an
//! anisotropic permeability along the gradient of a map, the equilibrated fluxes through the
//! facets (edges in 2D, triangles in 3D) and their conservative (Raviart-Thomas) velocity at the
//! quadrature points of every level, and the flows through the pressure boundaries.
//!
//! The QFunctions are C headers in `qfunctions/` ([`QFUNCTION_DIR`]), compiled by `build.rs`
//! for the CPU backends; backends which compile them at run time read them from there.
//!
//! Supported: triangles in 2D and tetrahedra in 3D, degree 1, one code path for both: the
//! dimension of the mesh selects the QFunctions (`qfunctions/`, the only code of one dimension)
//! and the sizes of the data per quadrature point; points and gradients are `[f64; 3]` (z = 0 in
//! 2D), diffusion tensors `[D00, D01, D02, D11, D12, D22]` (the entries with z not read in 2D).
//! The measure of a mesh is an area in 2D (um^2) and a volume in 3D (um^3), [`measure_unit`].
//! The conservative flux of a [`Flow`] is equilibrated on the graph of each vertex patch in both
//! dimensions ([`Flow::cell_fluxes`]). Every constructor is collective on the communicator of the
//! mesh.

mod afc;
mod agree;
mod balance;
mod coefficients;
mod components;
mod discretization;
mod exchange;
mod flow;
mod fluxes;
mod integral;
mod multigrid;
mod operators;
mod problem;
mod simplex;
mod vecops;

#[doc(hidden)]
pub use afc::Limiter;
pub use balance::{BoundaryInflow, MassBalance, UNTAGGED};
pub use coefficients::{PointData, coefficient_values};
pub use discretization::{Discretization, Floating};
pub use exchange::Exchange;
pub use flow::Flow;
pub use multigrid::{Multigrid, configure_multigrid};
pub use operators::{SharedOperator, SourceField, Terms, Transport};
pub use problem::{BuildReasons, Checkpoint, Exchanged, Inputs, Problem};
pub use vecops::{REDUCTION_BLOCK, install_matrix_vec_ops, install_vec_ops};

/// The absolute path of the directory of the QFunction sources.
pub const QFUNCTION_DIR: &str = env!("VOXSTRATA_PDE_QFUNCTIONS");

/// The unit of the measure of a mesh of dimension `dim` (of its cells, its components, the
/// amounts per measure): `um^2` in 2D, `um^3` in 3D.
pub fn measure_unit(dim: usize) -> &'static str {
    if dim == 3 { "um^3" } else { "um^2" }
}

#[derive(Debug, thiserror::Error)]
pub enum PdeError {
    /// A discretization this crate does not provide (yet).
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// A cell whose Jacobian determinant is not positive at a quadrature point: inverted
    /// (clockwise) or degenerate. `cell` is its global number on the level, `det` the
    /// determinant against PETSc's reference cell. The same error on every process.
    #[error("inverted element: cell {cell} has Jacobian determinant {det} (not positive)")]
    InvertedElement { cell: i64, det: f64 },
    #[error("mesh has no level {level} (it has {levels})")]
    NoLevel { level: usize, levels: usize },
    #[error("tag '{tag}' is not an essential boundary of the discretization; essential: {}",
        .essential.join(", "))]
    NotEssential { tag: String, essential: Vec<String> },
    /// Operators which are not one per level of the mesh, on the discretizations of
    /// [`Discretization::hierarchy`], for [`configure_multigrid`].
    #[error("not a multigrid hierarchy: {0}")]
    NotHierarchy(String),
    /// A zero on the diagonal of the finest assembled level of a multigrid, which
    /// [`Multigrid::bound_finest_smoother`] divides by. The same error on every process.
    #[error(
        "a zero on the diagonal of the finest level of the multigrid: no bound of its smoother"
    )]
    ZeroDiagonal,
    /// A coefficient which cannot be evaluated from its map at a quadrature point: outside the
    /// raster, or on a no-value pixel. The message names the map, the point and the area tag
    /// of its cell, and counts the points which fail. The same error on every process.
    #[error("{message}")]
    Map { message: String },
    /// The time integration of the field `field` failed: a solver diverged or a step failed.
    /// `reason` is the PETSc converged reason of the innermost solver which failed (for example
    /// `KSP DIVERGED_ITS`), with the attempts to take the step again; `t` the time reached (in
    /// s), at the last step which succeeded.
    #[error("time integration of field '{field}' failed at t = {t} s: {reason}")]
    Diverged {
        field: String,
        reason: String,
        t: f64,
    },
    /// A steady solve which did not converge: `solve` names it (for example `perfusion`),
    /// `reason` is the PETSc converged reason of its solver (for example `KSP DIVERGED_ITS`),
    /// with where it failed. The same error on every process.
    #[error("{solve} solve failed: {reason}")]
    SolveFailed { solve: String, reason: String },
    /// A step of a [`Problem`] left a value below zero beyond the tolerance of the solves, also
    /// when taken again with backward Euler (with `fallback`; without, the options chose a time
    /// integration which cannot fall back to it).
    #[error(
        "field '{field}' reached the negative concentration {value:e} mM at t = {t} s, beyond the \
         tolerance of the solves{}",
        if *.fallback { ", also with backward Euler" } else { " (no fallback to backward Euler \
         with the time integration of the options)" }
    )]
    Negative {
        field: String,
        t: f64,
        value: f64,
        fallback: bool,
    },
    /// The solution of a [`Problem`] has a value below zero beyond the tolerance of the solves
    /// before a step: data given to it (an initial condition, a change of [`Problem::modify`],
    /// a cell model which took more than the field held).
    #[error(
        "field '{field}' has the negative concentration {value:e} mM at t = {t} s before a step, \
         beyond the tolerance of the solves: negative data given to it"
    )]
    NegativeData { field: String, t: f64, value: f64 },
    /// A time to step to which is before the current time, or not finite.
    #[error("cannot step to t = {t} s from t = {time} s")]
    InvalidTime { t: f64, time: f64 },
    /// A tag through which the flow enters the domain (net inflow above 1e-10 of the largest
    /// net flow through a tag, [`Flow::tag_flows`]), without a dirichlet condition of a field
    /// with advection. The same error on every process.
    #[error(
        "tag '{tag}' has inflow; field '{field}' with advection needs a dirichlet condition there"
    )]
    Inflow { tag: String, field: String },
    /// A quantity of a [`Problem`] which needs a time step (the rate of change, for
    /// [`Problem::mass_balance`]), asked for at the time `t` (in s) before the first step, or
    /// before the first step after a new initial condition.
    #[error("no time step since t = {t} s: the rate of change is known at the end of a step")]
    NotStepped { t: f64 },
    /// A [`Problem`] whose time integration failed earlier (`failure`, at the time `t` in s): its
    /// solvers may be left in any state, so it does not step again.
    #[error("the problem failed at t = {t} s and cannot step again: {failure}")]
    Poisoned { failure: String, t: f64 },
    #[error(transparent)]
    Mesh(#[from] mesh::MeshError),
    #[error(transparent)]
    Petsc(#[from] petsc::Error),
    #[error(transparent)]
    Ceed(#[from] ceed::Error),
}

pub type Result<T, E = PdeError> = std::result::Result<T, E>;

impl PdeError {
    /// The error as a PETSc error, for callbacks called by PETSc.
    fn into_petsc(self) -> petsc::Error {
        match self {
            PdeError::Petsc(e) => e,
            e => petsc::Error {
                code: petsc::sys::PETSC_ERR_LIB,
                message: e.to_string(),
            },
        }
    }
}

/// The QFunctions of `qfunctions/qfunctions.c` and their sources.
mod qfunctions {
    use std::ffi::{c_int, c_void};

    use ceed::sys::{CeedInt, CeedQFunctionUser as QFunctionUser, CeedScalar};

    /// Declares the exported QFunctions (`int name(void *ctx, CeedInt Q, const CeedScalar *const
    /// *in, CeedScalar *const *out)`).
    macro_rules! qfunctions {
        ($($name:ident),*) => {
            unsafe extern "C" {
                $(
                    pub fn $name(
                        ctx: *mut c_void,
                        q: CeedInt,
                        input: *const *const CeedScalar,
                        output: *const *mut CeedScalar,
                    ) -> c_int;
                )*
            }
        };
    }

    qfunctions!(
        voxstrata_pde_ConvexFlux,
        voxstrata_pde_ConvexJacobian,
        voxstrata_pde_AffineJacobian,
        voxstrata_pde_SetupGeometry2D,
        voxstrata_pde_SetupGeometry3D,
        voxstrata_pde_QuadraturePoints2D,
        voxstrata_pde_QuadraturePoints3D,
        voxstrata_pde_Mass,
        voxstrata_pde_Values,
        voxstrata_pde_Transport2D,
        voxstrata_pde_Transport3D,
        voxstrata_pde_Velocity2D,
        voxstrata_pde_Velocity3D
    );

    /// The source of a QFunction, `/abs/dir/file.h:name`.
    macro_rules! source {
        ($file_name:literal) => {
            concat!(env!("VOXSTRATA_PDE_QFUNCTIONS"), "/", $file_name)
        };
    }

    pub const MASS: &str = source!("mass.h:Mass");
    pub const VALUES: &str = source!("mass.h:Values");

    /// A QFunction and its source.
    pub(crate) type Kernel = (QFunctionUser, &'static str);

    pub(crate) const CONVEX_FLUX: Kernel =
        (Some(voxstrata_pde_ConvexFlux), source!("afc.h:ConvexFlux"));
    pub(crate) const CONVEX_JACOBIAN: Kernel = (
        Some(voxstrata_pde_ConvexJacobian),
        source!("afc.h:ConvexJacobian"),
    );
    pub(crate) const AFFINE_JACOBIAN: Kernel = (
        Some(voxstrata_pde_AffineJacobian),
        source!("afc.h:AffineJacobian"),
    );
    pub(crate) const COPY: Kernel = (Some(voxstrata_pde_Values), VALUES);

    /// The QFunctions of the operators of one dimension, and the sizes of their data per
    /// quadrature point: `geometry` sets up the quadrature data (`geometry_size` components,
    /// `w det J` and `J^-1`, `GEOMETRY_<dim>D_SIZE` of `geometry.h`), `points` the coordinates
    /// of the points, `transport` and `velocity` read the point data (`data_size` components,
    /// `TRANSPORT_DATA_<dim>D_SIZE` of `transport.h`).
    #[derive(Debug)]
    pub(crate) struct Kernels {
        pub(crate) geometry: Kernel,
        pub(crate) points: Kernel,
        pub(crate) transport: Kernel,
        pub(crate) velocity: Kernel,
        pub(crate) geometry_size: usize,
        pub(crate) data_size: usize,
    }

    static KERNELS_2D: Kernels = Kernels {
        geometry: (
            Some(voxstrata_pde_SetupGeometry2D),
            source!("geometry.h:SetupGeometry2D"),
        ),
        points: (
            Some(voxstrata_pde_QuadraturePoints2D),
            source!("geometry.h:QuadraturePoints2D"),
        ),
        transport: (
            Some(voxstrata_pde_Transport2D),
            source!("transport.h:Transport2D"),
        ),
        velocity: (
            Some(voxstrata_pde_Velocity2D),
            source!("velocity.h:Velocity2D"),
        ),
        geometry_size: 5,
        data_size: 6,
    };

    static KERNELS_3D: Kernels = Kernels {
        geometry: (
            Some(voxstrata_pde_SetupGeometry3D),
            source!("geometry.h:SetupGeometry3D"),
        ),
        points: (
            Some(voxstrata_pde_QuadraturePoints3D),
            source!("geometry.h:QuadraturePoints3D"),
        ),
        transport: (
            Some(voxstrata_pde_Transport3D),
            source!("transport.h:Transport3D"),
        ),
        velocity: (
            Some(voxstrata_pde_Velocity3D),
            source!("velocity.h:Velocity3D"),
        ),
        geometry_size: 10,
        data_size: 10,
    };

    /// The kernels of dimension `dim`.
    ///
    /// Panics unless `dim` is 2 or 3 (the discretization supports no other).
    pub(crate) fn kernels(dim: usize) -> &'static Kernels {
        match dim {
            2 => &KERNELS_2D,
            3 => &KERNELS_3D,
            _ => panic!("no QFunctions of dimension {dim}"),
        }
    }
}
