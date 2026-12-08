//! Steady Darcy perfusion: the pressure of `-div(K grad p / mu) = 0` with fixed pressures on
//! boundary tags, the conservative velocity of its equilibrated facet fluxes and the primal
//! velocity `u = -K grad p / mu` at the quadrature points, on triangles (2D) and tetrahedra (3D).

use std::cell::RefCell;
use std::rc::Rc;

use ceed::{Ceed, ElemRestriction, EvalMode, FieldVector, Operator, QFunction};
use contracts::Perfusion;
use maps::Maps;
use mesh::Mesh;
use petsc::{Fe, Ksp, OptionsScope, Point, Vector, sys};

use crate::coefficients::{coefficient_values, map_gradients};
use crate::fluxes::Fluxes;
use crate::operators::PointValues;
use crate::{
    Discretization, Floating, PdeError, PointData, Result, SharedOperator, SourceField, Terms,
    Transport, configure_multigrid,
};

/// The options prefix of the pressure solves.
const PREFIX: &str = "perfusion_";

/// The options every pressure solve sets before those of the caller, who may override them: a
/// solver which does not converge is an error ([`PdeError::SolveFailed`]), not a wrong
/// pressure; and the residual reduced by `1e-12`.
///
/// The tolerance is tighter than the `1e-10` of [`crate::Problem`]: the flows through the
/// pressure tags come from the residual at the Dirichlet dofs, which is more sensitive to the
/// error of the solve than the pressure itself. With `1e-10`, the flows of a manufactured
/// anisotropic solution on 2 and 3 processes differed from those on one by up to `2.5e-10`
/// relative (the L2 norms of pressure and velocity by `4e-12`), and the velocity of a uniform
/// flow, which P1 represents exactly, was off by `1.1e-10`; with `1e-12`, by below `2e-12` and
/// `1e-11`. The pressure is solved once per level, so the few more iterations cost little.
const DEFAULTS: &str = "-ksp_error_if_not_converged -ksp_rtol 1e-12";

/// The unit of pressures (of the contracts): the name of the component of the pressure, for
/// viewers.
const PRESSURE_UNIT: &str = "Pa";

/// The unit of velocities (of the contracts): the name of each component of the velocity, for
/// viewers.
const VELOCITY_UNIT: &str = "um/s";

/// The steady Darcy perfusion of a [`Perfusion`] on a [`Mesh`]: the pressure `p` (Pa) of
///
/// `-div(K grad p / mu) = 0`, `p` fixed on the tags of `Perfusion::boundaries`,
///
/// no flow through the rest of the boundary (the natural boundary condition), `mu` the
/// viscosity (Pa*s) and `K` the permeability (um^2), a tensor at each point:
///
/// `K = k_across I + w (k_along - k_across) t t^T`, `t = g / |g|`, `w = |g|^2 / (|g|^2 + g0^2)`,
///
/// with `g` the gradient (1/um) of the direction map (of a raster [`maps::Map::gradient`], of a
/// vertex map the elementwise gradient of its P1 field, [`Discretization::p1_gradients`]) and `g0`
/// (1/um) of `Perfusion::direction`, and `k_along`, `k_across` coefficients (numbers or tables
/// over maps, [`crate::coefficient_values`]). Where the gradient vanishes `K` blends smoothly to
/// `k_across I`. As computed, `w t t^T = g g^T / (|g|^2 + g0^2)`, which needs no direction where
/// `g = 0`. `K` is symmetric positive definite for positive `k_along`, `k_across` (checked by
/// the contracts).
///
/// Velocity (um/s): the primal velocity `u = -K grad p / mu` of the P1 pressure
/// ([`Flow::primal_velocity`]) is not conservative: its normal component jumps between the
/// cells, and does not vanish on walls without flow (the condition is natural, so weak). The
/// velocity a transport is carried by ([`Flow::velocity`]) is conservative: the lowest-order
/// Raviart-Thomas field of the fluxes (um^dim/s) through the facets of the cells, edges in 2D
/// and triangles in 3D ([`Flow::cell_fluxes`], [`Flow::boundary_fluxes`]), equilibrated from the
/// residual of the discrete equations vertex patch by vertex patch (as Ladeveze, and Ainsworth
/// and Oden; Larson and Niklasson 2004): the moments of each vertex are the solution, closest to
/// the moments of the primal velocity in the least squares sense, of the equations on the graph
/// of its patch, whose nodes are its cells and whose links are its facets, in both dimensions.
/// So the fluxes out of every cell add up to zero, the flux through each facet of a wall without
/// pressure condition is zero, and the fluxes through the facets of each pressure tag add up to
/// its flow ([`Flow::tag_flows`]). It converges at the order of the primal velocity, 1. Where
/// the boundary touches itself at a point, the cells around it are not connected through their
/// facets at it: in 2D the point is two vertices of the mesh, one per side ([`Mesh::load`]), so
/// that no flow passes there; in 3D such a vertex is an error. Both velocities are at the
/// quadrature points, not projected onto a finite element space. Where no facet of a vertex is
/// free (inside the domain, or on walls), the residual of the vertex, rounding after the
/// iterative refinement of the solve, is taken by the cell of the smallest global number
/// around it (see `crate::fluxes`).
///
/// Discretization: P1 on every level of the mesh, with the pressure tags essential, and the
/// operator `-div(D grad p)`, `D = K / mu`, of [`Transport`] ([`Terms::Steady`]). The pressure
/// is solved on every level, each from the same equation discretized on the level: the finest
/// gives the pressure, and each level the velocity at its own quadrature points, consistent
/// with its own mesh (for the operators of the coarser levels of a multigrid preconditioner of
/// a transport equation carried by the flow).
///
/// Solver: CG on the shell operator of the level, preconditioned by geometric multigrid over the
/// levels up to it ([`configure_multigrid`]; level 0 by its coarse solver, algebraic multigrid,
/// alone), with one step of iterative refinement (the residual solved for once more): the fluxes
/// conserve mass in each cell up to the residual at the free dofs, which the refinement takes from
/// about `1e-11` of the largest flow through a node to rounding. PETSc options: the solvers have
/// the options prefix `perfusion_`, and read, lowest precedence first: the defaults
/// `-ksp_error_if_not_converged -ksp_rtol 1e-12` (a tighter tolerance than that of
/// [`crate::Problem`], for the flows through the tags); the options of the caller (`petsc_options`
/// of [`Flow::solve`], written without the prefix); options under the prefix already in the global
/// options database (the command line, for example `-perfusion_ksp_monitor`). The solves of every
/// level read them. The options are set while the solve runs only ([`OptionsScope`]).
///
/// Boundary flows ([`Flow::tag_flows`]): the net flow into the domain through each pressure tag
/// (um^2/s in 2D, um^3/s in 3D, positive for inflow), from the residual of the full discrete
/// equation at the dofs the tag constrains (the consistent flux): testing the equation with the
/// function of a constrained dof `i` gives
/// `R_i = a(p, v_i) - int f v_i = int_boundary (D grad p . n) v_i`, and `D grad p . n = -u . n`
/// is the inflow. A dof several tags constrain counts for the tag listed last, whose pressure it
/// has. The flows of the tags add up to the inflow through the
/// whole boundary, `-int f` (zero for [`Flow::solve`]), to the tolerance of the solve.
///
/// Islands: a connected component of the mesh (cells joined through their vertices) which no
/// pressure tag reaches, for example a part of the domain bounded by walls alone, has a pressure
/// determined up to a constant only. Its pressure is 0, every dof of it essential
/// ([`Discretization::pinned_hierarchy`]): no flow, a velocity and facet fluxes of exactly zero
/// there, and the flow elsewhere as without it. [`Flow::islands`] tells their number and area.
///
/// Processes: as for [`crate::Problem`], the results depend on the number of processes up to
/// the tolerance of the linear solves: with the defaults, L2 norms, facet fluxes and flows
/// through the tags on 1, 2 and 3 processes agree within about `2e-12` relative on the unit
/// square. The patch of a vertex at the boundary of the part of a process is solved on the
/// level distributed with an overlap of one cell. Every error is the same on every process.
#[derive(Debug)]
pub struct Flow {
    /// The finest level, with the pressure tags essential.
    disc: Discretization,
    /// The finest level without essential boundaries: its local vectors are those of `disc`.
    free: Discretization,
    /// The pressure on the finest level: a global vector of `disc`.
    pressure: Vector,
    /// The pressure on the finest level with its Dirichlet values: a local vector of `disc`.
    pressure_local: Vector,
    /// The conservative velocity at the quadrature points of each level, coarse first.
    velocity: Vec<Vec<[f64; 3]>>,
    /// The primal velocity at the quadrature points of each level, coarse first.
    primal_velocity: Vec<Vec<[f64; 3]>>,
    /// The fluxes out of each local cell through the facets of its cone, of each level, coarse
    /// first.
    cell_fluxes: Vec<Vec<[f64; 4]>>,
    /// The flux out of the domain through each facet of the boundary on this process, of each
    /// level, coarse first, sorted by facet.
    boundary_fluxes: Vec<Vec<(Point, f64)>>,
    tag_flows: Vec<(String, f64)>,
    /// The mean of the principal permeabilities over each local cell of the finest level.
    cell_permeability: Vec<[f64; 2]>,
    /// The islands of the finest level.
    islands: Floating,
    values: PointValues,
}

/// The Dirichlet values and the source of a manufactured solution.
#[derive(Clone, Copy)]
struct Manufactured<'a> {
    exact: &'a dyn Fn([f64; 3]) -> f64,
    source: &'a dyn Fn([f64; 3]) -> f64,
}

impl Flow {
    /// The flow of `perfusion` on `mesh`, with the maps of `maps` (read for the cells of this
    /// process, see [`Mesh::local_bounds`]: the direction map and those of tables of `k_along`
    /// and `k_across`), and with the PETSc options `petsc_options`, which override the
    /// defaults and give way to options under the prefix `perfusion_` already in the database
    /// (see [`Flow`]). Collective.
    ///
    /// `perfusion` is valid (`contracts::Study::validate`): positive viscosity, permeabilities
    /// and `g0`.
    ///
    /// Errors: [`PdeError::Unsupported`] without pressure boundaries or with terminal
    /// conductances (the voxel engine's trees mode reads them), or (on every process) if no
    /// connected component of the mesh has a point of a pressure tag (the pressure is not
    /// determined), for a viscosity or `g0` which is not positive, or (on every process) for a
    /// pressure tag whose flow cannot leave through facets of the boundary of the tag (a tag on
    /// facets inside the domain, on cells or on vertices or edges alone), naming the tag: the
    /// equilibrated fluxes of the conservative velocity need it on facets of the boundary; (on
    /// every process) for a vertex where the boundary of a 3D mesh touches itself (its cells not
    /// connected through their facets at it); [`PdeError::Mesh`] for a pressure tag the mesh does
    /// not have, listing its tags; [`PdeError::Map`] (on every process) if a map cannot be
    /// evaluated at a quadrature point of a level, naming the coefficient (`k_along`, `k_across` or
    /// `direction`); [`PdeError::SolveFailed`] if a pressure solve does not converge, naming the
    /// level; [`PdeError::Petsc`] if a pressure solve is running (it owns the options of the
    /// prefix) or PETSc rejects the options.
    pub fn solve(
        mesh: &Mesh,
        perfusion: &Perfusion,
        maps: &Maps,
        ceed: &Ceed,
        petsc_options: &str,
    ) -> Result<Flow> {
        Flow::build(mesh, perfusion, maps, ceed, petsc_options, None)
    }

    /// As [`Flow::solve`], for convergence tests: the pressure fixed to `exact` at the nodes of
    /// the pressure tags (whose pressures are ignored), and `-div(K grad p / mu) = source`.
    #[doc(hidden)]
    pub fn solve_manufactured(
        mesh: &Mesh,
        perfusion: &Perfusion,
        maps: &Maps,
        ceed: &Ceed,
        petsc_options: &str,
        exact: &dyn Fn([f64; 3]) -> f64,
        source: &dyn Fn([f64; 3]) -> f64,
    ) -> Result<Flow> {
        let manufactured = Manufactured { exact, source };
        Flow::build(
            mesh,
            perfusion,
            maps,
            ceed,
            petsc_options,
            Some(manufactured),
        )
    }

    fn build(
        mesh: &Mesh,
        perfusion: &Perfusion,
        maps: &Maps,
        ceed: &Ceed,
        petsc_options: &str,
        manufactured: Option<Manufactured<'_>>,
    ) -> Result<Flow> {
        if perfusion.boundaries.is_empty() {
            return Err(PdeError::Unsupported(
                "perfusion without pressure boundaries: the pressure is not determined".into(),
            ));
        }
        if !perfusion.terminal_conductance_total_um3_per_s_pa.is_empty() {
            return Err(PdeError::Unsupported(
                "perfusion.terminal_conductance_total_um3_per_s_pa: a mesh has no vessel terminals; \
                 the voxel engine's trees mode alone reads it"
                    .into(),
            ));
        }
        let mut positive = vec![("viscosity", perfusion.viscosity)];
        if let Some(direction) = &perfusion.direction {
            positive.push(("direction g0", direction.g0));
        }
        for (what, value) in positive {
            if !(value > 0.0 && value.is_finite()) {
                return Err(PdeError::Unsupported(format!(
                    "perfusion {what} {value} (not positive and finite)"
                )));
            }
        }
        let mut boundaries = Vec::with_capacity(perfusion.boundaries.len());
        for boundary in &perfusion.boundaries {
            boundaries.push((mesh.tag(&boundary.tag)?.name, boundary.pressure));
        }
        let _options = OptionsScope::new(PREFIX, &[DEFAULTS, petsc_options])?;

        let essential: Vec<&str> = boundaries.iter().map(|(tag, _)| tag.as_str()).collect();
        let levels = Discretization::pinned_hierarchy(mesh, ceed, 1, &essential)?;
        let finest = levels.len() - 1;
        // The coefficients of the finest level first: a map error names a point of the level of
        // the pressure, where there is one.
        let mut data = levels
            .iter()
            .rev()
            .map(|level| Ok(Rc::new(permeability(level, perfusion, maps)?)))
            .collect::<Result<Vec<_>>>()?;
        data.reverse();
        let operators = levels
            .iter()
            .zip(&data)
            .map(|(level, data)| {
                let mut op = Transport::new(level, Rc::clone(data), Terms::Steady)?;
                op.share_assembly_buffer(&levels[finest]);
                Ok(SharedOperator(Rc::new(RefCell::new(op))))
            })
            .collect::<Result<Vec<_>>>()?;

        let mut velocity = Vec::with_capacity(levels.len());
        let mut primal_velocity = Vec::with_capacity(levels.len());
        let mut cell_fluxes = Vec::with_capacity(levels.len());
        let mut boundary_fluxes = Vec::with_capacity(levels.len());
        let mut solution = None;
        for (l, disc) in levels.iter().enumerate() {
            let (pressure, local) =
                solve_level(mesh, disc, &operators[..=l], &boundaries, manufactured)?;
            primal_velocity.push(point_velocity(disc, &data[l], &local)?);
            let source: Vec<f64> = match manufactured {
                None => vec![0.0; disc.num_quadrature_points()],
                Some(Manufactured { source, .. }) => disc
                    .quadrature_points()
                    .iter()
                    .map(|&x| source(x))
                    .collect(),
            };
            let fluxes =
                Fluxes::equilibrate(disc, data[l].diffusion(), &source, &local, &essential)?;
            velocity.push(fluxes.velocity(disc));
            cell_fluxes.push(fluxes.cells().to_vec());
            boundary_fluxes.push(fluxes.boundary().to_vec());
            solution = Some((pressure, local));
        }
        let (pressure, pressure_local) = solution.expect("a mesh has a level");
        let disc = levels[finest].clone();
        // For viewers of the pressure (see `Flow::local_pressure`); the clone is a handle of the
        // same DM.
        disc.dm()
            .clone()
            .set_field_names(0, "pressure", &[PRESSURE_UNIT])?;

        let free = disc.without_essential(mesh, finest)?;
        let tag_flows = tag_flows(
            &disc,
            &free,
            &data[finest],
            &pressure_local,
            &essential,
            manufactured,
        )?;
        let cell_permeability =
            cell_means(&disc, &principal_permeabilities(&disc, perfusion, maps)?);
        Ok(Flow {
            cell_permeability,
            values: PointValues::new(&disc)?,
            islands: disc.floating(),
            disc,
            free,
            pressure,
            pressure_local,
            velocity,
            primal_velocity,
            cell_fluxes,
            boundary_fluxes,
            tag_flows,
        })
    }

    /// The conservative velocity (um/s) at the quadrature points of the local cells of level
    /// `level` of the mesh (coarse first), in the layout of
    /// [`Discretization::quadrature_points`] of any discretization of the level: the
    /// lowest-order Raviart-Thomas field of the facet fluxes of the level
    /// ([`Flow::cell_fluxes`]), from the pressure solved on that level (see [`Flow`]).
    ///
    /// Panics if the mesh has no level `level`.
    pub fn velocity(&self, level: usize) -> &[[f64; 3]] {
        &self.velocity[level]
    }

    /// The primal velocity `u = -K grad p / mu` (um/s) at the quadrature points of the local
    /// cells of level `level` of the mesh (coarse first), in the layout of
    /// [`Flow::velocity`]: not conservative, for output and comparison.
    ///
    /// Panics if the mesh has no level `level`.
    pub fn primal_velocity(&self, level: usize) -> &[[f64; 3]] {
        &self.primal_velocity[level]
    }

    /// The volume flux (um^dim/s: um^2/s in 2D, um^3/s in 3D) out of each local cell of level
    /// `level` of the mesh (coarse first) through each facet of its cone (edges in 2D, triangles
    /// in 3D), in the order of the cone; the fourth entry is 0 in 2D. The cells are in the order
    /// of the local cells (as in every discretization of the level). The fluxes out of each cell
    /// add up to zero, to rounding (with a source, as for [`Flow::solve_manufactured`], to its
    /// integral over the cell); the two cells of a facet have opposite fluxes through it, on
    /// every process which has them.
    ///
    /// Panics if the mesh has no level `level`.
    pub fn cell_fluxes(&self, level: usize) -> &[[f64; 4]] {
        &self.cell_fluxes[level]
    }

    /// The volume flux (um^dim/s) out of the domain through each facet of the boundary on this
    /// process (each facet of the boundary is on one process), on level `level` of the mesh
    /// (coarse first), by facet (a point of the DM of the level, the same in every discretization
    /// of it), sorted. Through a facet of a wall without pressure condition it is exactly 0.0;
    /// the fluxes through the facets of a pressure tag add up to minus its flow
    /// ([`Flow::tag_flows`]). The normal component of the conservative velocity is constant on a
    /// facet, the flux over the measure of the facet: for the advective boundary terms of a
    /// transport problem ([`PointData::with_backflow`], [`crate::MassBalance`]).
    ///
    /// Panics if the mesh has no level `level`.
    pub fn boundary_fluxes(&self, level: usize) -> &[(Point, f64)] {
        &self.boundary_fluxes[level]
    }

    /// The net flow into the domain through each pressure tag (um^2/s in 2D, um^3/s in 3D, positive
    /// for inflow), in the order of `Perfusion::boundaries`: from the residual of the discrete
    /// equation at the dofs the tag constrains (see [`Flow`]). The same on every process.
    pub fn tag_flows(&self) -> &[(String, f64)] {
        &self.tag_flows
    }

    /// The islands of the mesh: its connected components which no pressure tag reaches, whose
    /// pressure is 0 and which have no flow (see [`Flow`]); their number and measure (an area in
    /// um^2 in 2D, a volume in um^3 in 3D, [`crate::measure_unit`]). The
    /// same on every process.
    pub fn islands(&self) -> Floating {
        self.islands
    }

    /// The number of levels of the mesh of the flow: [`Flow::velocity`] has one per level.
    pub fn levels(&self) -> usize {
        self.velocity.len()
    }

    /// The pressure (Pa) on the finest level: a global vector of [`Flow::discretization`],
    /// without the essential dofs.
    pub fn pressure(&self) -> &Vector {
        &self.pressure
    }

    /// The discretization of the pressure: the finest level, with the pressure tags essential.
    pub fn discretization(&self) -> &Discretization {
        &self.disc
    }

    /// The pressure as a new local vector of [`Flow::discretization`]: the entries of the local
    /// cells, ghosts and the pressures of the tags included. For viewers: the field of the DM
    /// is named `pressure` and its component after the unit, `Pa`, and the vector has an empty
    /// name, so that a VTK viewer names its point data `pressure.Pa`. Collective.
    pub fn local_pressure(&self) -> Result<Vector> {
        let mut local = self.disc.local_vector()?;
        self.pressure_local
            .with_array(|values| local.with_array_mut(|copy| copy.copy_from_slice(values)))??;
        local.set_name("")?;
        Ok(local)
    }

    /// The pressure (Pa) at each local vertex of the finest level, in the order of the local
    /// vertices (depth 0 of its DM), ghosts and the pressures of the tags included: the input of
    /// [`Mesh::gather_vertex_values`], for the store of a run. Not collective.
    pub fn vertex_pressure(&self) -> Result<Vec<f64>> {
        let dm = self.disc.dm();
        let offsets = dm
            .depth_stratum(0)?
            .map(|v| dm.local_dofs(v).map(|dofs| dofs.start))
            .collect::<petsc::Result<Vec<_>>>()?;
        Ok(self
            .pressure_local
            .with_array(|p| offsets.iter().map(|&i| p[i]).collect())?)
    }

    /// The mean of the conservative velocity ([`Flow::velocity`], um/s) over each local cell of
    /// the finest level, in the order of the local cells: `sum_q w_q u_q / sum_q w_q` over the
    /// quadrature points of the cell, the value of the lowest-order Raviart-Thomas field (linear
    /// in the cell) at its centroid. z = 0 in 2D. For the store of a run. Not collective.
    pub fn cell_velocity(&self) -> Vec<[f64; 3]> {
        cell_means(&self.disc, &self.velocity[self.velocity.len() - 1])
    }

    /// The mean of the principal permeabilities (um^2) of `K` over each local cell of the finest
    /// level, in the order of the local cells, as [`Flow::cell_velocity`]: `[along, across]`, the
    /// eigenvalue of `K` along the direction `t` of the direction map, `k_across + w (k_along -
    /// k_across)`, and the one across it, `k_across` (see [`Flow`]; both `k_across` without a
    /// direction). For the store of a run. Not collective.
    pub fn cell_permeability(&self) -> &[[f64; 2]] {
        &self.cell_permeability
    }

    /// The L2 norm of the error of the pressure against `exact` on the finest level, by the
    /// quadrature of the discretization. Collective.
    pub fn pressure_l2_error(&self, exact: impl Fn([f64; 3]) -> f64) -> Result<f64> {
        let mut values = vec![0.0; self.disc.num_quadrature_points()];
        self.values.apply(&self.pressure_local, &mut values)?;
        let local: f64 = values
            .iter()
            .zip(self.disc.quadrature_points())
            .zip(self.disc.quadrature_weights())
            .map(|((p, &x), w)| w * (p - exact(x)).powi(2))
            .sum();
        Ok(self.disc.dm().comm().sum_real(local)?.sqrt())
    }

    /// The velocities of the finest level at the nodes, for output only: the lumped L2 projection
    /// of the conservative velocity ([`Flow::velocity`]) and of the primal velocity
    /// ([`Flow::primal_velocity`]), `u_i = int u v_i / int v_i` for the P1 function `v_i` of node
    /// `i`. A new local vector of a DM of the finest level with two P1 fields of as many components
    /// as the dimension each (x, y and z), named `velocity` and `primal_velocity`, each component
    /// after the unit, `um/s`; at each node the components of the first field, then of the second.
    /// The vector has an empty name, so that a VTK viewer writes the point vectors `velocity` and
    /// `primal_velocity`. Collective.
    pub fn nodal_velocity(&self) -> Result<Vector> {
        let free = &self.free;
        let finest = self.velocity.len() - 1;
        let velocities = [&self.velocity[finest], &self.primal_velocity[finest]];
        let mut source = SourceField::new(free)?;
        let mut global = free.global_vector()?;
        let mut local = free.local_vector()?;
        let mut integral = |value: &dyn Fn(usize) -> f64| -> Result<Vec<f64>> {
            for (i, s) in source.values_mut().iter_mut().enumerate() {
                *s = value(i);
            }
            source.apply(&mut global)?;
            free.dm().global_to_local(&global, &mut local)?;
            Ok(local.with_array(<[f64]>::to_vec)?)
        };
        // int v_i, then int u_c v_i of each component of each velocity, at the entries of local
        // vectors of `free`.
        let dim = free.dimension();
        let mass = integral(&|_| 1.0)?;
        let mut moments = Vec::with_capacity(2 * dim);
        for velocity in velocities {
            for component in (0..dim).map(|c| move |i: usize| velocity[i][c]) {
                moments.push(integral(&component)?);
            }
        }

        let mut dm = free.dm().clone_mesh()?;
        let fe = Fe::lagrange(dim, dim, true, 1, 2)?;
        dm.add_field(&fe)?;
        dm.add_field(&fe)?;
        dm.create_ds()?;
        let units = vec![VELOCITY_UNIT; dim];
        dm.set_field_names(0, "velocity", &units)?;
        dm.set_field_names(1, "primal_velocity", &units)?;
        let mut nodal = Vector::create_local(&dm)?;
        let mut entries = Vec::new();
        for point in free.dm().depth_stratum(0)? {
            let i = free.dm().local_dofs(point)?.start;
            let entry = dm.local_dofs(point)?.start;
            entries.push((
                entry,
                moments.iter().map(|m| m[i] / mass[i]).collect::<Vec<_>>(),
            ));
        }
        nodal.with_array_mut(|values| {
            values.fill(0.0);
            for (entry, u) in entries {
                values[entry..entry + u.len()].copy_from_slice(&u);
            }
        })?;
        nodal.set_name("")?;
        Ok(nodal)
    }
}

/// The mean of `values` (`N` per point, at the quadrature points of the local cells of `disc`)
/// over each local cell: `sum_q w_q v_q / sum_q w_q`.
fn cell_means<const N: usize>(disc: &Discretization, values: &[[f64; N]]) -> Vec<[f64; N]> {
    let q = disc.points_per_cell();
    values
        .chunks_exact(q)
        .zip(disc.quadrature_weights().chunks_exact(q))
        .map(|(v, w)| {
            let measure: f64 = w.iter().sum();
            std::array::from_fn(|c| v.iter().zip(w).map(|(v, w)| w * v[c]).sum::<f64>() / measure)
        })
        .collect()
}

/// The data of the operator `-div(D grad p)` on `disc`: `D = K / mu` at the quadrature points
/// (see [`Flow`]), mass and reaction zero. Collective.
///
/// Errors (on every process): [`PdeError::Map`], naming the coefficient.
fn permeability(disc: &Discretization, perfusion: &Perfusion, maps: &Maps) -> Result<PointData> {
    let diffusion = tensors(disc, perfusion, maps)?;
    let n = diffusion.len();
    Ok(PointData::new(vec![0.0; n], vec![0.0; n], diffusion))
}

/// `D = K / mu` (see [`Flow`]) as `[D00, D01, D02, D11, D12, D22]` at the quadrature points of
/// the local cells of `disc` (the gradient of the direction map has z = 0 in 2D, and so have the
/// entries with z). Collective.
///
/// Errors (on every process): [`PdeError::Map`], naming the coefficient.
fn tensors(disc: &Discretization, perfusion: &Perfusion, maps: &Maps) -> Result<Vec<[f64; 6]>> {
    let mu = perfusion.viscosity;
    Ok(permeability_terms(disc, perfusion, maps)?
        .into_iter()
        .map(|(across, s, g)| {
            // w (k_along - k_across) t t^T = s g g^T.
            let mut d = [0.0; 6];
            let mut k = 0;
            for i in 0..3 {
                for j in i..3 {
                    let along = s * g[i] * g[j];
                    d[k] = (if i == j { across + along } else { along }) / mu;
                    k += 1;
                }
            }
            d
        })
        .collect())
}

/// The principal permeabilities (um^2) of `K` at the quadrature points of the local cells of
/// `disc`: `[along, across]`, its eigenvalue along `t`, `k_across + w (k_along - k_across)`, and
/// that of the directions across it, `k_across` (both `k_across` without a direction).
/// Collective.
///
/// Errors (on every process): [`PdeError::Map`], naming the coefficient.
fn principal_permeabilities(
    disc: &Discretization,
    perfusion: &Perfusion,
    maps: &Maps,
) -> Result<Vec<[f64; 2]>> {
    Ok(permeability_terms(disc, perfusion, maps)?
        .into_iter()
        .map(|(across, s, g)| [across + s * g.iter().map(|c| c * c).sum::<f64>(), across])
        .collect())
}

/// `K = k_across I + s g g^T` at the quadrature points of the local cells of `disc` as
/// `(k_across, s, g)`, `s = (k_along - k_across) / (|g|^2 + g0^2)` (see [`Flow`]), `g` the
/// gradient of the direction map; `s` and `g` zero without a direction (K isotropic).
/// Collective.
///
/// Errors (on every process): [`PdeError::Map`], naming the coefficient.
fn permeability_terms(
    disc: &Discretization,
    perfusion: &Perfusion,
    maps: &Maps,
) -> Result<Vec<(f64, f64, [f64; 3])>> {
    let named = |what: &str, e: PdeError| match e {
        PdeError::Map { message } => PdeError::Map {
            message: format!("perfusion, {what}: {message}"),
        },
        e => e,
    };
    let k_across =
        coefficient_values(disc, &perfusion.k_across, maps).map_err(|e| named("k_across", e))?;
    let (Some(direction), Some(along)) = (&perfusion.direction, &perfusion.k_along) else {
        // No map to orient K along: K is the isotropic k_across, and k_along, which the contract
        // refuses without a direction, is not there to be used.
        return Ok((k_across.iter()).map(|&k| (k, 0.0, [0.0; 3])).collect());
    };
    let k_along = coefficient_values(disc, along, maps).map_err(|e| named("k_along", e))?;
    let gradients = map_gradients(disc, &direction.map, maps).map_err(|e| named("direction", e))?;
    let g0 = direction.g0;
    Ok(gradients
        .iter()
        .zip(k_along.iter().zip(&k_across))
        .map(|(g, (&along, &across))| {
            let s = (along - across) / (g.iter().map(|c| c * c).sum::<f64>() + g0 * g0);
            (across, s, *g)
        })
        .collect())
}

/// The pressure on the level of `disc`, the last of the levels of `operators` (the operators
/// of the levels up to it): a global vector, and a local vector with the Dirichlet values
/// (the pressures of `boundaries`, in order, or the manufactured values). Collective.
fn solve_level(
    mesh: &Mesh,
    disc: &Discretization,
    operators: &[SharedOperator],
    boundaries: &[(String, f64)],
    manufactured: Option<Manufactured<'_>>,
) -> Result<(Vector, Vector)> {
    let level = operators.len() - 1;
    let mut local = disc.local_vector()?;
    local.set(0.0)?;
    for (tag, pressure) in boundaries {
        match manufactured {
            None => disc.set_essential_values(&mut local, tag, *pressure)?,
            Some(Manufactured { exact, .. }) => {
                let dofs = disc.essential_dofs(tag)?;
                let nodes = disc.node_coordinates();
                local.with_array_mut(|values| {
                    for &i in dofs {
                        values[i] = exact(nodes[i]);
                    }
                })?;
            }
        }
    }
    // A p = b - A g, for the Dirichlet values g and the load b of the source.
    let op = &operators[level];
    let mut rhs = load(disc, manufactured)?;
    let mut lifted = disc.global_vector()?;
    op.0.borrow().apply_local(&local, &mut lifted)?;
    rhs.axpy(-1.0, &lifted)?;

    let mut a = disc.shell_matrix(op.clone())?;
    a.set_spd()?;
    let mut ksp = Ksp::create(&disc.dm().comm())?;
    ksp.set_options_prefix(PREFIX)?;
    ksp.set_operators(&a, &a)?;
    ksp.set_type("cg")?;
    let _multigrid = configure_multigrid(&mut ksp, mesh, operators, true)?;
    ksp.set_from_options()?;
    let diverged = |reason: String| PdeError::SolveFailed {
        solve: "perfusion".to_string(),
        reason: format!("{reason} (pressure on level {level})"),
    };
    let solve = |ksp: &mut Ksp, b: &Vector, x: &mut Vector| -> Result<()> {
        x.set(0.0)?;
        match ksp.solve(b, x) {
            Err(e) if e.code == sys::PETSC_ERR_NOT_CONVERGED => {
                let reason = ksp.converged_reason()?;
                Err(diverged(if reason.diverged() {
                    format!("KSP {reason}")
                } else {
                    e.message.lines().next().unwrap_or_default().to_string()
                }))
            }
            Err(e) => Err(e.into()),
            Ok(()) => {
                let reason = ksp.converged_reason()?;
                if reason.diverged() {
                    return Err(diverged(format!("KSP {reason}")));
                }
                Ok(())
            }
        }
    };
    let mut pressure = disc.global_vector()?;
    solve(&mut ksp, &rhs, &mut pressure)?;
    // One step of iterative refinement: the residual left at the free dofs (with the defaults
    // about 1e-11 of the largest flow through a node of a pressure tag) is solved for once more,
    // which takes it to rounding. The equilibrated fluxes conserve mass in each cell up to it.
    let mut product = disc.global_vector()?;
    a.mult(&pressure, &mut product)?;
    let mut residual = disc.global_vector()?;
    residual.set(0.0)?;
    residual.axpy(1.0, &rhs)?;
    residual.axpy(-1.0, &product)?;
    let mut correction = disc.global_vector()?;
    solve(&mut ksp, &residual, &mut correction)?;
    pressure.axpy(1.0, &correction)?;
    disc.dm().global_to_local(&pressure, &mut local)?;
    Ok((pressure, local))
}

/// The load of the source of `manufactured` on `disc`, `int f v` for the test functions of
/// the global dofs; zero without one. Collective.
fn load(disc: &Discretization, manufactured: Option<Manufactured<'_>>) -> Result<Vector> {
    let mut b = disc.global_vector()?;
    match manufactured {
        None => b.set(0.0)?,
        Some(Manufactured { source: f, .. }) => {
            let mut source = SourceField::new(disc)?;
            for (s, &x) in source.values_mut().iter_mut().zip(disc.quadrature_points()) {
                *s = f(x);
            }
            source.apply(&mut b)?;
        }
    }
    Ok(b)
}

/// The velocity `-D grad p` at the quadrature points of `disc`, with `D` of `data`, for the
/// pressure of the local vector `pressure` (with its Dirichlet values), in the layout of
/// [`Discretization::quadrature_points`].
fn point_velocity(
    disc: &Discretization,
    data: &PointData,
    pressure: &Vector,
) -> Result<Vec<[f64; 3]>> {
    let shared = disc.shared();
    let ceed = &shared.ceed;
    let (dim, kernels) = (shared.dim, shared.kernels);
    let q = disc.points_per_cell();
    let n = disc.num_quadrature_points();
    // SAFETY: the fields match what Velocity<dim>D reads and writes; no context.
    let (velocity, source) = kernels.velocity;
    let mut qf = unsafe { QFunction::interior(ceed, 1, velocity, source) }?;
    qf.add_input("dp", dim, EvalMode::Grad)?;
    qf.add_input("q_data", kernels.geometry_size, EvalMode::None)?;
    qf.add_input("p_data", kernels.data_size, EvalMode::None)?;
    qf.add_output("u", dim, EvalMode::None)?;
    let mut op = Operator::new(ceed, &qf)?;
    op.set_field(
        "dp",
        Some(&shared.restriction),
        Some(&shared.basis),
        FieldVector::Active,
    )?;
    op.set_field(
        "q_data",
        Some(&shared.q_data_restriction),
        None,
        FieldVector::Passive(&shared.q_data),
    )?;
    data.with_packed(ceed, q, dim, |p_data| {
        op.set_field(
            "p_data",
            Some(&shared.p_data_restriction),
            None,
            FieldVector::Passive(p_data),
        )?;
        Ok(())
    })?;
    // Cell e holds u_x, u_y (and u_z) of its points: [e][c][q].
    let cells = n / q;
    let restriction = ElemRestriction::strided_with(ceed, cells, q, dim, n * dim, [1, q, q * dim])?;
    op.set_field("u", Some(&restriction), None, FieldVector::Active)?;
    let mut u = vec![0.0; n * dim];
    pressure.with_array(|p| op.apply_slices(p, &mut u))??;
    Ok(u.chunks_exact(dim * q)
        .flat_map(|cell| {
            (0..q).map(move |i| {
                let mut u = [0.0; 3];
                for (c, u) in u.iter_mut().enumerate().take(dim) {
                    *u = cell[c * q + i];
                }
                u
            })
        })
        .collect())
}

/// The flows into the domain through the tags `tags` (see [`Flow::tag_flows`]), of the
/// pressure `pressure` (a local vector of `disc`, with its Dirichlet values) with the
/// coefficients `data` of `disc`: the residual of the equation on `free` (the level of `disc`
/// without essential boundaries, with the same local vectors) summed over the dofs each tag
/// constrains in `disc`. Collective.
fn tag_flows(
    disc: &Discretization,
    free: &Discretization,
    data: &Rc<PointData>,
    pressure: &Vector,
    tags: &[&str],
    manufactured: Option<Manufactured<'_>>,
) -> Result<Vec<(String, f64)>> {
    // R = A p - b on every dof.
    let steady = Transport::new(free, Rc::clone(data), Terms::Steady)?;
    let mut residual = free.global_vector()?;
    steady.apply_local(pressure, &mut residual)?;
    let b = load(free, manufactured)?;
    residual.axpy(-1.0, &b)?;

    let flows = disc.essential_sums(free, &residual, tags)?;
    Ok(tags.iter().map(|tag| tag.to_string()).zip(flows).collect())
}
