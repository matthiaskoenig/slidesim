//! The P1 discretization of a mesh level: `PetscFE`, section, and libCEED restrictions, bases
//! and quadrature geometry.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashSet};
use std::ops::{Deref, Range};
use std::rc::{Rc, Weak};

use ceed::{Basis, CVector, Ceed, ElemRestriction, EvalMode, FieldVector, Operator, QFunction};
use mesh::Mesh;
use petsc::{AsVecMut, Dm, Fe, InsertMode, LocalOffsets, Matrix, ShellOperator, Vector, sys};

use crate::agree::agree;
use crate::components::components;
use crate::qfunctions::{Kernels, kernels};
use crate::simplex::Simplex;
use crate::{PdeError, Result};

/// The label of the DM of a pinned discretization which marks the cells of its floating
/// components ([`Discretization::pinned_hierarchy`]).
const FLOATING_LABEL: &str = "pde_floating";

/// The connected components of the cells of a level of a mesh (cells joined through their
/// vertices) which no essential boundary reaches, which [`Discretization::pinned_hierarchy`] pins:
/// their number and their measure (`area`: um^2 in 2D, um^3 in 3D, [`crate::measure_unit`]). The
/// same on every process and for any number of processes (the measure up to rounding).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Floating {
    pub count: usize,
    pub area: f64,
}

/// The P1 discretization of one level of a [`Mesh`], shared by the operators built on it.
///
/// It owns its own DM: a clone of the level ([`Dm::clone_mesh`]) with the P1 field and the
/// essential boundaries, so several discretizations of a level do not interfere.
///
/// Vectors: global vectors ([`Discretization::global_vector`]) hold the dofs a process owns,
/// without essential dofs; local vectors ([`Discretization::local_vector`]) hold every dof of
/// the local cells, ghosts and essential dofs included.
///
/// Values at quadrature points (see [`Discretization::quadrature_points`]) are stored cell by
/// cell, in the order of the local cells: point `q` of local cell `e` at `e * Q + q`, for `Q`
/// points per cell.
///
/// Points and gradients are `[f64; 3]` in both dimensions, with z = 0 in 2D.
#[derive(Clone, Debug)]
pub struct Discretization {
    shared: Rc<Shared>,
}

/// A facet of the boundary of the domain ([`Discretization::boundary_facets`]): an edge in 2D, a
/// triangle in 3D.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BoundaryFacet {
    /// The facet, a point of the DM.
    pub(crate) point: petsc::Point,
    /// Its cell, as an index of the local cells (see [`Discretization`]).
    pub(crate) cell: usize,
    /// The entries of local vectors of its vertices, the first `count` (see
    /// [`BoundaryFacet::vertices`]).
    vertices: [usize; 3],
    count: usize,
    /// The outward normal, of the measure of the facet (its length in 2D, its area in 3D).
    pub(crate) normal: [f64; 3],
}

impl BoundaryFacet {
    /// The entries of local vectors of its vertices (as many as the dimension), in the order of
    /// its closure.
    pub(crate) fn vertices(&self) -> &[usize] {
        &self.vertices[..self.count]
    }
}

/// What the operators of a discretization share.
#[derive(Debug)]
pub(crate) struct Shared {
    pub(crate) dm: Dm,
    geometry: Rc<Geometry>,
    /// For each entry of a local vector, its global index (negative for essential dofs).
    pub(crate) local_to_global: Rc<Vec<i64>>,
    /// The sizes of global vectors: on this process, and in all.
    pub(crate) global_sizes: (usize, usize),
    /// The length of local vectors.
    pub(crate) local_size: usize,
    /// The essential tags and the local dofs they constrain, in the order given.
    essential: Vec<(String, Vec<usize>)>,
    /// The floating components pinned, see [`Discretization::pinned_hierarchy`].
    floating: Floating,
    /// The area tags of the mesh (its tags of the dimension of the mesh), sorted by name: the
    /// same on every process.
    pub(crate) area_tags: Vec<String>,
    /// For each local cell, the index in `area_tags` of its area tag, if any.
    cell_tags: Vec<Option<u32>>,
    /// Events on the discretization, for tests of the reuse of operators.
    pub(crate) counts: Counts,
}

impl Deref for Shared {
    type Target = Geometry;

    fn deref(&self) -> &Geometry {
        &self.geometry
    }
}

/// Boundary-independent data for one local P1 layout, affine mesh and libCEED context.
#[derive(Debug)]
pub(crate) struct Geometry {
    // Keep the original DM alive while its identity is used in the cache.
    source: Dm,
    quadrature: petsc::Quadrature,
    /// Owned exterior facets, independent of boundary labels and essential constraints.
    boundary_facets: Vec<BoundaryFacet>,
    /// Live global numberings of fields on this layout, including constrained entries.
    numberings: RefCell<Vec<Weak<Vec<i64>>>>,
    /// Numeric COO work buffer reused by operators on this geometry.
    pub(crate) assembly: Rc<RefCell<Vec<f64>>>,
    pub(crate) afc_workspaces: RefCell<Vec<Rc<crate::afc::device::Workspace>>>,
    pub(crate) ceed: Ceed,
    /// The dimension of the mesh, 2 or 3.
    pub(crate) dim: usize,
    /// The QFunctions of the dimension, and the sizes of the data per point.
    pub(crate) kernels: &'static Kernels,
    /// The P1 field: local vector to element nodes.
    pub(crate) restriction: ElemRestriction,
    pub(crate) basis: Basis,
    /// The quadrature geometry (`kernels.geometry_size` components per point).
    pub(crate) q_data: CVector,
    pub(crate) q_data_restriction: ElemRestriction,
    /// One value per quadrature point, in the layout of [`Discretization`].
    pub(crate) point_restriction: ElemRestriction,
    /// The point data of the transport operator (`kernels.data_size` components per point).
    pub(crate) p_data_restriction: ElemRestriction,
    points: Vec<[f64; 3]>,
    /// The weights of the points: `w det J`, in the layout of [`Discretization`].
    weights: Vec<f64>,
    /// The coordinates of the node of each entry of a local vector.
    nodes: Vec<[f64; 3]>,
    /// The local dofs of the nodes of each local cell, [cell][node] (closure order, the order of
    /// the basis).
    cell_dofs: Vec<usize>,
    /// The values of the basis functions at the quadrature points of the reference cell,
    /// [point][node].
    basis_values: Vec<f64>,
}

thread_local! {
    static GEOMETRIES: RefCell<Vec<Weak<Geometry>>> = const { RefCell::new(Vec::new()) };
}

impl Geometry {
    fn for_layout(
        source: &Dm,
        dm: &Dm,
        ceed: &Ceed,
        fe: &Fe,
        offsets: &LocalOffsets,
        dim: usize,
    ) -> Result<Rc<Self>> {
        let x_offsets = dm.coordinate_dm()?.local_offsets(0)?;
        let coordinates = dm.local_coordinates()?;
        let quadrature = fe.quadrature()?;
        let local_size = offsets.local_size;
        let kernels = kernels(dim);
        let num_cells = offsets.num_cells;
        if x_offsets.num_cells != num_cells
            || x_offsets.cell_size != offsets.cell_size
            || x_offsets.num_comp != dim
            || x_offsets.local_size != coordinates.len()
        {
            return Err(PdeError::Unsupported(format!(
                "a cell restriction of {} cells for local vectors of length \
                 {local_size}, and of {} cells with {} components for {} coordinates",
                num_cells,
                x_offsets.num_cells,
                x_offsets.num_comp,
                coordinates.len()
            )));
        }

        // A DM reference can be mutated through another handle. Check the actual affine
        // geometry and cell layout in addition to the source and backend identities.
        let cached = GEOMETRIES.with_borrow_mut(|entries| {
            entries.retain(|entry| entry.strong_count() > 0);
            entries.iter().filter_map(Weak::upgrade).find(|geometry| {
                geometry.source.as_raw() == source.as_raw()
                    && geometry.ceed.as_raw() == ceed.as_raw()
                    && geometry.quadrature == quadrature
                    && geometry.dim == dim
                    && geometry.nodes.len() == local_size
                    && geometry.cell_dofs.len() == offsets.offsets.len()
                    && geometry
                        .cell_dofs
                        .iter()
                        .zip(offsets.offsets.iter().zip(&x_offsets.offsets))
                        .all(|(&dof, (&offset, &x))| {
                            let x = x as usize;
                            dof == offset as usize
                                && geometry.nodes[dof][..dim] == coordinates[x..x + dim]
                        })
            })
        });
        // Building geometry checks orientation collectively. Rebuild on every process
        // if even one lacks a matching live entry.
        if dm.comm().max_int(cached.is_none().into())? == 0 {
            return Ok(cached.expect("all processes have matching geometry"));
        }
        // The node of an entry of a local vector: a vertex, where the coordinate restriction
        // has the coordinates of the same node of the same cell.
        let mut nodes = vec![[f64::NAN; 3]; local_size];
        for (&dof, &x) in offsets.offsets.iter().zip(&x_offsets.offsets) {
            let (dof, x) = (dof as usize, x as usize);
            let mut node = [0.0; 3];
            node[..dim].copy_from_slice(&coordinates[x..x + dim]);
            nodes[dof] = node;
        }

        let tabulation = fe.tabulation()?;
        let basis = basis_of(ceed, &quadrature, &tabulation, 1)?;
        let basis_x = basis_of(ceed, &quadrature, &tabulation, dim)?;
        let basis_values = tabulation.values;
        let cell_dofs = offsets.offsets.iter().map(|&d| d as usize).collect();
        let q = basis.num_quadrature_points();
        let restriction = restriction_of(ceed, offsets, 1)?;
        let restriction_x = restriction_of(ceed, &x_offsets, dim)?;
        let x = CVector::from_slice(ceed, &coordinates)?;
        let per_point = |num_comp: usize| {
            ElemRestriction::strided_with(
                ceed,
                num_cells,
                q,
                num_comp,
                num_cells * q * num_comp,
                [1, q, q * num_comp],
            )
        };
        let geometry_size = kernels.geometry_size;
        let q_data_restriction = per_point(geometry_size)?;
        let point_restriction = per_point(1)?;
        let p_data_restriction = per_point(kernels.data_size)?;

        // The geometry: w det(J) and J^-1 at every point.
        // SAFETY: the fields match what SetupGeometry<dim>D reads and writes; no context.
        let (geometry, geometry_source) = kernels.geometry;
        let mut qf_geometry = unsafe { QFunction::interior(ceed, 1, geometry, geometry_source) }?;
        qf_geometry.add_input("dx", dim * dim, EvalMode::Grad)?;
        qf_geometry.add_input("weight", 1, EvalMode::Weight)?;
        qf_geometry.add_output("q_data", geometry_size, EvalMode::None)?;
        let mut op = Operator::new(ceed, &qf_geometry)?;
        op.set_field(
            "dx",
            Some(&restriction_x),
            Some(&basis_x),
            FieldVector::Active,
        )?;
        op.set_field("weight", None, Some(&basis_x), FieldVector::None)?;
        op.set_field(
            "q_data",
            Some(&q_data_restriction),
            None,
            FieldVector::Active,
        )?;
        let mut q_data = CVector::new(ceed, q_data_restriction.l_size())?;
        op.apply(&x, &mut q_data)?;
        check_orientation(
            dm,
            &q_data,
            geometry_size,
            &basis.quadrature_weights()?,
            num_cells,
        )?;
        // w det(J) at [e][0][q].
        let weights = q_data.with_array(|values| {
            values
                .chunks_exact(geometry_size * q)
                .flat_map(|cell| cell[..q].iter().copied())
                .collect()
        })?;

        // The coordinates of the points.
        // SAFETY: the fields match what QuadraturePoints<dim>D reads and writes; no context.
        let (points, points_source) = kernels.points;
        let mut qf_points = unsafe { QFunction::interior(ceed, 1, points, points_source) }?;
        qf_points.add_input("x", dim, EvalMode::Interp)?;
        qf_points.add_output("x_q", dim, EvalMode::None)?;
        let mut op = Operator::new(ceed, &qf_points)?;
        op.set_field(
            "x",
            Some(&restriction_x),
            Some(&basis_x),
            FieldVector::Active,
        )?;
        let points_restriction = per_point(dim)?;
        op.set_field("x_q", Some(&points_restriction), None, FieldVector::Active)?;
        let mut x_q = vec![0.0; points_restriction.l_size()];
        op.apply_slices(&coordinates, &mut x_q)?;
        // Cell e holds x, y (and z) of its points: [e][c][q].
        let points = x_q
            .chunks_exact(dim * q)
            .flat_map(|cell| {
                (0..q).map(move |i| {
                    let mut x = [0.0; 3];
                    for (c, x) in x.iter_mut().enumerate().take(dim) {
                        *x = cell[c * q + i];
                    }
                    x
                })
            })
            .collect();

        let mut geometry = Geometry {
            boundary_facets: Vec::new(),
            numberings: RefCell::default(),
            source: source.clone(),
            quadrature,
            ceed: ceed.clone(),
            dim,
            kernels,
            assembly: Rc::default(),
            afc_workspaces: RefCell::default(),
            restriction,
            basis,
            q_data,
            q_data_restriction,
            point_restriction,
            p_data_restriction,
            points,
            weights,
            nodes,
            cell_dofs,
            basis_values,
        };
        geometry.boundary_facets = geometry.collect_boundary_facets(dm)?;
        let geometry = Rc::new(geometry);
        GEOMETRIES.with_borrow_mut(|entries| entries.push(Rc::downgrade(&geometry)));
        Ok(geometry)
    }

    fn numbering(&self, indices: Vec<i64>) -> Rc<Vec<i64>> {
        let mut numberings = self.numberings.borrow_mut();
        numberings.retain(|entry| entry.strong_count() > 0);
        if let Some(shared) = numberings
            .iter()
            .filter_map(Weak::upgrade)
            .find(|live| live.as_slice() == indices)
        {
            return shared;
        }
        let shared = Rc::new(indices);
        numberings.push(Rc::downgrade(&shared));
        shared
    }

    fn collect_boundary_facets(&self, dm: &Dm) -> Result<Vec<BoundaryFacet>> {
        let faces = dm.boundary_faces()?;
        let mine = || -> Result<_> {
            let cells = dm.height_stratum(0)?;
            let ghosts = dm.ghost_points()?;
            let vertices = dm.depth_stratum(0)?;
            let mut facets = Vec::new();
            for point in faces {
                if ghosts.binary_search(&point).is_ok() {
                    continue;
                }
                let support = dm.support(point)?;
                let facet = match support.as_slice() {
                    &[cell] if cells.contains(&cell) => {
                        self.facet(dm, point, (cell - cells.start) as usize, &vertices)?
                    }
                    _ => None,
                };
                let Some(facet) = facet else {
                    return Err(PdeError::Unsupported(format!(
                        "boundary facet {point} with {} cells, or not of the vertices of its cell",
                        support.len()
                    )));
                };
                facets.push(facet);
            }
            Ok(facets)
        };
        agree(&dm.comm(), mine())
    }

    /// The facet `point` of the local cell `cell`, with its outward normal from the cell (the
    /// [`Simplex::facet_normal`] of the vertex of the cell not on it); `None` unless its vertices
    /// are `dim` vertices of the cell. `vertices` is the vertex stratum of the DM.
    fn facet(
        &self,
        dm: &Dm,
        point: petsc::Point,
        cell: usize,
        vertices: &Range<petsc::Point>,
    ) -> Result<Option<BoundaryFacet>> {
        let dim = self.dim;
        let mut facet = [0; 3];
        let mut count = 0;
        for p in dm.closure(point)? {
            if vertices.contains(&p) {
                if count == dim {
                    return Ok(None);
                }
                facet[count] = dm.local_dofs(p)?.start;
                count += 1;
            }
        }
        let nodes = dim + 1;
        let Some(dofs) = self.cell_dofs.get(cell * nodes..(cell + 1) * nodes) else {
            return Ok(None);
        };
        let on_facet = &facet[..count];
        let mut opposite = dofs
            .iter()
            .enumerate()
            .filter(|(_, d)| !on_facet.contains(d));
        let (Some((opposite, _)), None, true) = (opposite.next(), opposite.next(), count == dim)
        else {
            return Ok(None);
        };
        let corners: Vec<[f64; 3]> = dofs.iter().map(|&d| self.nodes[d]).collect();
        Ok(Some(BoundaryFacet {
            point,
            cell,
            vertices: facet,
            count,
            normal: Simplex::new(&corners).facet_normal(opposite),
        }))
    }
}

/// The number of times an event happened on a [`Discretization`], for tests of the reuse of
/// operators.
#[derive(Debug, Default)]
pub(crate) struct Counts {
    /// Jacobians built on it ([`crate::Transport::new`] of [`crate::Terms::Jacobian`]).
    pub(crate) jacobians: Cell<usize>,
    /// Multigrid preconditioners configured with it as their finest level
    /// ([`crate::configure_multigrid`]).
    pub(crate) multigrids: Cell<usize>,
    /// Assemblies of a Jacobian on it into its matrix, at a shift
    /// ([`crate::Transport::reassemble`], also by [`crate::Transport::assemble`]).
    pub(crate) jacobian_assemblies: Cell<usize>,
}

impl Counts {
    /// Counts one more `event`.
    pub(crate) fn count(event: &Cell<usize>) {
        event.set(event.get() + 1);
    }
}

/// PETSc requests a simplex rule of exact degree twice the quadrature order.
fn quadrature_order() -> Result<usize> {
    match petsc::global_option("-pde_quadrature_degree")?.as_deref() {
        Some("2") => Ok(1),
        None | Some("4") => Ok(2),
        Some(value) => Err(PdeError::Unsupported(format!(
            "-pde_quadrature_degree expects 2 or 4, got {value:?}"
        ))),
    }
}

impl Discretization {
    /// The P`degree` discretization of level `level` of `mesh` (coarse first, see
    /// [`Mesh::levels`]) with natural boundary conditions everywhere. Collective.
    ///
    /// Errors: [`PdeError::Unsupported`] unless `degree` is 1 and the mesh is of triangles in
    /// 2D or of tetrahedra in 3D; [`PdeError::NoLevel`]; [`PdeError::InvertedElement`] if a cell
    /// has a non-positive Jacobian determinant (on every process).
    pub fn new(mesh: &Mesh, level: usize, ceed: &Ceed, degree: u32) -> Result<Discretization> {
        Discretization::with_essential(mesh, level, ceed, degree, &[])
    }

    /// As [`Discretization::new`], with essential (Dirichlet) boundaries on the tags `essential`:
    /// the dofs on the points they mark, and on their closure, are constrained and left out of
    /// global vectors. Operators see zero values there, unless set in a local vector
    /// ([`Discretization::set_essential_values`]). Errors also for a tag the mesh does not have
    /// ([`PdeError::Mesh`]).
    pub fn with_essential(
        mesh: &Mesh,
        level: usize,
        ceed: &Ceed,
        degree: u32,
        essential: &[&str],
    ) -> Result<Discretization> {
        Discretization::build(mesh, level, ceed, degree, essential, None, false)
    }

    /// The discretizations of every level of `mesh`, coarse first, each as
    /// [`Discretization::with_essential`], and each the next coarser level of the one after it
    /// ([`Dm::set_coarse_dm`] of their DMs): the hierarchy of geometric multigrid
    /// ([`crate::configure_multigrid`]). Collective.
    pub fn hierarchy(
        mesh: &Mesh,
        ceed: &Ceed,
        degree: u32,
        essential: &[&str],
    ) -> Result<Vec<Discretization>> {
        Discretization::levels(mesh, ceed, degree, essential, false)
    }

    /// As [`Discretization::hierarchy`], with the floating components of each level pinned: the
    /// connected components of its cells (cells joined through their vertices, across processes)
    /// without an essential dof, on which an operator of diffusion alone, with natural boundary
    /// conditions, determines a solution up to a constant only. Every dof of a floating component
    /// is essential, of value zero (a local vector holds zero there unless set otherwise), so
    /// such a solution is zero there, exactly. [`Discretization::floating`] tells their number
    /// and measure. Collective.
    ///
    /// A component has an essential dof if a point of the closure of one of its cells is marked
    /// by an essential tag. A part of a 3D mesh which touches the rest only along an edge or at a
    /// vertex is of the component of the rest. Where the boundary of a 2D mesh touches itself,
    /// [`Mesh::load`] splits the vertex, so there the components are those of cells joined
    /// through their edges.
    ///
    /// Errors also (on every process) [`PdeError::Unsupported`] if no component has an
    /// essential dof: nothing would be left to solve for.
    pub fn pinned_hierarchy(
        mesh: &Mesh,
        ceed: &Ceed,
        degree: u32,
        essential: &[&str],
    ) -> Result<Vec<Discretization>> {
        Discretization::levels(mesh, ceed, degree, essential, true)
    }

    /// The floating components of a discretization of [`Discretization::pinned_hierarchy`],
    /// pinned to zero; none for other discretizations.
    pub fn floating(&self) -> Floating {
        self.shared.floating
    }

    /// The discretizations of [`Discretization::hierarchy`], with the floating components pinned
    /// if `pin_floating` ([`Discretization::pinned_hierarchy`]).
    fn levels(
        mesh: &Mesh,
        ceed: &Ceed,
        degree: u32,
        essential: &[&str],
        pin_floating: bool,
    ) -> Result<Vec<Discretization>> {
        let mut levels: Vec<Discretization> = Vec::with_capacity(mesh.levels().len());
        for level in 0..mesh.levels().len() {
            let coarse = levels.last().map(Discretization::dm);
            let disc =
                Discretization::build(mesh, level, ceed, degree, essential, coarse, pin_floating)?;
            levels.push(disc);
        }
        Ok(levels)
    }

    /// The discretization of [`Discretization::with_essential`], with the DM `coarse` as the
    /// next coarser level of its DM, if given, and its floating components pinned if
    /// `pin_floating` ([`Discretization::pinned_hierarchy`]).
    fn build(
        mesh: &Mesh,
        level: usize,
        ceed: &Ceed,
        degree: u32,
        essential: &[&str],
        coarse: Option<&Dm>,
        pin_floating: bool,
    ) -> Result<Discretization> {
        if degree != 1 {
            return Err(PdeError::Unsupported(format!(
                "elements of degree {degree} (only degree 1 is supported)"
            )));
        }
        let levels = mesh.levels();
        let source = levels.get(level).ok_or(PdeError::NoLevel {
            level,
            levels: levels.len(),
        })?;
        let dim = source.dimension()?;
        if dim != 2 && dim != 3 {
            return Err(PdeError::Unsupported(format!(
                "meshes of dimension {dim} (dimensions 2 and 3 are supported)"
            )));
        }
        // A process without cells has no cell type: the processes decide together.
        let other_cells = !source.height_stratum(0)?.is_empty() && !source.is_simplex()?;
        if source.comm().max_int(other_cells.into())? > 0 {
            return Err(PdeError::Unsupported(
                "cells other than simplices (triangles or tetrahedra)".to_string(),
            ));
        }
        let tags = essential
            .iter()
            .map(|name| mesh.tag(name))
            .collect::<Result<Vec<_>, _>>()?;
        let degree = degree as usize;

        let mut dm = source.clone_mesh()?;
        dm.set_linear_algebra_from_options()?;
        if let Some(coarse) = coarse {
            dm.set_coarse_dm(coarse)?;
        }
        // The affine coordinate element, for the restriction of the coordinates.
        dm.set_coordinate_disc(None, false)?;
        let fe = Fe::lagrange(dim, 1, true, degree, quadrature_order()?)?;
        dm.add_field(&fe)?;
        dm.create_ds()?;
        for tag in &tags {
            let values = dm.label_values_global(&tag.name)?;
            dm.add_essential_boundary(&tag.name, &tag.name, &values, 0)?;
        }
        let floating = if pin_floating {
            pin_floating_components(source, &mut dm, essential)?
        } else {
            Floating::default()
        };
        // The first vector creates the section (collective).
        let global = Vector::create_global(&dm)?;
        let global_sizes = (global.local_size()?, global.size()?);
        let local_size = Vector::create_local(&dm)?.local_size()?;
        let local_to_global = dm
            .local_to_global_indices()?
            .into_iter()
            .map(i64::from)
            .collect();
        let essential = tags
            .iter()
            .map(|tag| Ok((tag.name.clone(), constrained_dofs(&dm, &tag.name)?)))
            .collect::<Result<Vec<_>>>()?;

        let offsets = dm.local_offsets(0)?;
        let (area_tags, cell_tags) = area_tags(mesh, &dm, dim)?;
        if offsets.local_size != local_size || cell_tags.len() != offsets.num_cells {
            return Err(PdeError::Unsupported(format!(
                "a cell restriction of {} cells and {} local entries for {} cells and {local_size} local entries",
                offsets.num_cells,
                offsets.local_size,
                cell_tags.len()
            )));
        }
        let geometry = Geometry::for_layout(source, &dm, ceed, &fe, &offsets, dim)?;

        Ok(Discretization {
            shared: Rc::new(Shared {
                dm,
                local_to_global: geometry.numbering(local_to_global),
                geometry,
                global_sizes,
                local_size,
                essential,
                floating,
                area_tags,
                cell_tags,
                counts: Counts::default(),
            }),
        })
    }

    pub(crate) fn from_shared(shared: Rc<Shared>) -> Discretization {
        Discretization { shared }
    }

    pub(crate) fn shared(&self) -> &Rc<Shared> {
        &self.shared
    }

    /// The DM of the discretization: the mesh level with the P1 field and the essential
    /// boundaries.
    pub fn dm(&self) -> &Dm {
        &self.shared.dm
    }

    /// The libCEED context of the operators.
    pub fn ceed(&self) -> &Ceed {
        &self.shared.ceed
    }

    /// The dimension of the mesh: 2 (triangles) or 3 (tetrahedra).
    pub fn dimension(&self) -> usize {
        self.shared.dim
    }

    /// The physical coordinates of the quadrature points of the local cells, cell by cell (see
    /// [`Discretization`]; z = 0 in 2D).
    pub fn quadrature_points(&self) -> &[[f64; 3]] {
        &self.shared.points
    }

    /// The weights of the quadrature points of the local cells, in the layout of
    /// [`Discretization::quadrature_points`]: the quadrature weight times the Jacobian
    /// determinant, so that `sum_q weights[q] f(x_q)` is the integral of `f` over the local cells.
    pub fn quadrature_weights(&self) -> &[f64] {
        &self.shared.weights
    }

    /// The local dofs of the nodes of each local cell, `nodes_per_cell` per cell (in the order
    /// of [`Discretization::basis_values`]).
    pub(crate) fn cell_dofs(&self) -> &[usize] {
        &self.shared.cell_dofs
    }

    /// The values of the basis functions at the quadrature points of a cell, [point][node]:
    /// the value of a field at point `q` of cell `e` is
    /// `sum_b basis_values[q * nodes + b] u[cell_dofs[e * nodes + b]]`.
    pub(crate) fn basis_values(&self) -> &[f64] {
        &self.shared.basis_values
    }

    /// The number of quadrature points of each cell.
    pub fn points_per_cell(&self) -> usize {
        self.shared.basis.num_quadrature_points()
    }

    /// The name of the area tag of local cell `cell` (in the order of the local cells, see
    /// [`Discretization`]): of the tags of the dimension of the mesh, the one which marks the
    /// cell, the first by name if several do. `None` if no area tag marks it, or there is no such
    /// local cell.
    pub fn cell_area_tag(&self, cell: usize) -> Option<String> {
        self.cell_area_tag_index(cell)
            .map(|i| self.shared.area_tags[i].clone())
    }

    /// The index of the area tag of local cell `cell` in the area tags of the discretization,
    /// which are the same on every process (see [`Discretization::cell_area_tag`]).
    pub(crate) fn cell_area_tag_index(&self, cell: usize) -> Option<usize> {
        let index = (*self.shared.cell_tags.get(cell)?)?;
        Some(index as usize)
    }

    /// The coordinates of the nodes of the entries of local vectors: of the vertices, for P1
    /// (z = 0 in 2D).
    pub fn node_coordinates(&self) -> &[[f64; 3]] {
        &self.shared.nodes
    }

    /// Sets the global vector `u` to the interpolant of `f`, the values of `f` at the nodes of
    /// its dofs (essential dofs are not in `u`). Collective.
    pub fn interpolate(&self, f: impl Fn([f64; 3]) -> f64, u: &mut Vector) -> Result<()> {
        let mut local = self.local_vector()?;
        local.with_array_mut(|values| {
            for (v, &x) in values.iter_mut().zip(&self.shared.nodes) {
                *v = f(x);
            }
        })?;
        self.shared
            .dm
            .local_to_global(&local, InsertMode::Insert, u)?;
        Ok(())
    }

    /// The load of inward boundary fluxes, `sum_i int_(Gamma_i) q_i v` for the test functions
    /// `v` of the global dofs, as a global vector: `fluxes` are pairs of a tag of facets
    /// `Gamma_i` (edges in 2D, triangles in 3D) and a flux `q_i` (in mM*um/s, uniform on the
    /// tag). Each facet counts once, on the process which owns it; the other points of the tags
    /// (vertices, and edges in 3D) are ignored. Collective.
    ///
    /// Errors (on every process): [`PdeError::Unsupported`] if a tag marks cells (a region,
    /// whose refinements mark interior facets too), or for a facet which is not of a cell and as
    /// many of its vertices as the dimension.
    pub fn boundary_load(&self, fluxes: &[(&str, f64)]) -> Result<Vector> {
        let dm = &self.shared.dm;
        let comm = dm.comm();
        // The points of the tags on this process, and the first tag which marks cells here.
        let mine = || -> Result<_> {
            let cells = dm.height_stratum(0)?;
            let mut tagged = Vec::with_capacity(fluxes.len());
            let mut marking = None;
            for (k, &(tag, _)) in fluxes.iter().enumerate() {
                let mut points = BTreeSet::new();
                for value in dm.label_values(tag)? {
                    points.extend(dm.stratum_points(tag, value)?);
                }
                if marking.is_none() && points.iter().any(|p| cells.contains(p)) {
                    marking = Some(k);
                }
                tagged.push(points);
            }
            Ok((tagged, marking))
        };
        let (tagged, marking) = agree(&comm, mine())?;
        // The first tag which marks cells on any process, as the largest of its complement.
        let count = fluxes.len() as sys::PetscInt;
        let first = count - comm.max_int(marking.map_or(0, |k| count - k as sys::PetscInt))?;
        if first < count {
            return Err(PdeError::Unsupported(format!(
                "a boundary flux on tag '{}', which marks cells",
                fluxes[first as usize].0
            )));
        }
        // P1 on a facet F of measure |F|: q |F| / dim to each of its dim vertices.
        let mine = || -> Result<_> {
            let cells = dm.height_stratum(0)?;
            let facets = dm.height_stratum(1)?;
            let ghosts = dm.ghost_points()?;
            let vertices = dm.depth_stratum(0)?;
            let mut contributions = Vec::new();
            for (&(tag, q), points) in fluxes.iter().zip(tagged) {
                for point in points {
                    if !facets.contains(&point) || ghosts.binary_search(&point).is_ok() {
                        continue;
                    }
                    let exterior = &self.shared.geometry.boundary_facets;
                    let facet =
                        match exterior.binary_search_by_key(&point, |f| f.point) {
                            Ok(i) => Some(exterior[i]),
                            // A flux tag can also mark an internal interface.
                            Err(_) => match dm.support(point)?.first() {
                                Some(&cell) if cells.contains(&cell) => self
                                    .shared
                                    .geometry
                                    .facet(dm, point, (cell - cells.start) as usize, &vertices)?,
                                _ => None,
                            },
                        };
                    let Some(facet) = facet else {
                        return Err(PdeError::Unsupported(format!(
                            "facet {point} of tag '{tag}' without a cell of its vertices"
                        )));
                    };
                    let [nx, ny, nz] = facet.normal;
                    let measure = nx.hypot(ny).hypot(nz);
                    let share = q * measure / self.shared.dim as f64;
                    contributions.extend(facet.vertices().iter().map(|&i| (i, share)));
                }
            }
            Ok(contributions)
        };
        let contributions = agree(&comm, mine())?;
        let mut local = self.local_vector()?;
        local.with_array_mut(|values| {
            values.fill(0.0);
            for (i, v) in contributions {
                values[i] += v;
            }
        })?;
        let mut load = self.global_vector()?;
        load.zero()?;
        dm.local_to_global(&local, InsertMode::Add, &mut load)?;
        Ok(load)
    }

    /// The owned exterior facets with their local vertices and outward normals.
    pub(crate) fn boundary_facets(&self) -> impl Iterator<Item = BoundaryFacet> + '_ {
        self.shared.geometry.boundary_facets.iter().copied()
    }

    /// The number of quadrature points of the local cells.
    pub fn num_quadrature_points(&self) -> usize {
        self.shared.points.len()
    }

    /// A new global vector (`DMCreateGlobalVector`), without essential dofs. Collective.
    pub fn global_vector(&self) -> Result<Vector> {
        Ok(Vector::create_global(&self.shared.dm)?)
    }

    /// A new local vector (`DMCreateLocalVector`), with ghost and essential dofs.
    pub fn local_vector(&self) -> Result<Vector> {
        Ok(Vector::create_local(&self.shared.dm)?)
    }

    /// A shell matrix on global vectors of this discretization, applied by `op`. Collective.
    pub fn shell_matrix(&self, op: impl ShellOperator + 'static) -> Result<Matrix> {
        let (local, global) = self.shared.global_sizes;
        Ok(Matrix::shell(
            &self.shared.dm.comm(),
            local,
            global,
            Box::new(op),
        )?)
    }

    /// Sets the essential dofs of the tag `tag` in the local vector `local` to `value` (a
    /// Dirichlet value; the dofs of the closure of a point shared by several essential tags take
    /// the value of the tag set last). An error if `tag` is not one of the essential tags.
    pub fn set_essential_values(&self, local: &mut Vector, tag: &str, value: f64) -> Result<()> {
        let dofs = self.essential_dofs(tag)?;
        let length = local.local_size()?;
        if length != self.shared.local_size {
            return Err(PdeError::Petsc(petsc::Error {
                code: sys::PETSC_ERR_ARG_SIZ,
                message: format!(
                    "a vector of length {length} is not a local vector (length {})",
                    self.shared.local_size
                ),
            }));
        }
        local.with_array_mut(|values| {
            for &i in dofs {
                values[i] = value;
            }
        })?;
        Ok(())
    }

    /// The discretization of the same level of `mesh` without essential boundaries, whose local
    /// vectors are those of this one (the same entries for the same nodes): for residuals at
    /// the essential dofs ([`Discretization::essential_sums`]). `level` is the level of this
    /// one. Collective.
    ///
    /// Errors (on every process): [`PdeError::Unsupported`] if the local vectors differ.
    pub(crate) fn without_essential(&self, mesh: &Mesh, level: usize) -> Result<Discretization> {
        let free = Discretization::new(mesh, level, &self.shared.ceed, 1)?;
        let same_layout = free.node_coordinates() == self.node_coordinates();
        if self.dm().comm().max_int((!same_layout).into())? > 0 {
            return Err(PdeError::Unsupported(
                "local vectors of a level which differ with and without essential boundaries"
                    .into(),
            ));
        }
        Ok(free)
    }

    /// The sums of the entries of `residual`, a global vector of `free` (this level without
    /// essential boundaries, [`Discretization::without_essential`]), over the dofs each of the
    /// essential tags `tags` constrains here: a dof of several of them counts for the one
    /// listed last, as its Dirichlet value does. The same on every process. Collective.
    pub(crate) fn essential_sums(
        &self,
        free: &Discretization,
        residual: &Vector,
        tags: &[&str],
    ) -> Result<Vec<f64>> {
        // The indicator of the dofs of each tag, as a global vector of `free`: 1 where any
        // process marks the dof.
        let mut indicators = Vec::with_capacity(tags.len());
        let mut local = free.local_vector()?;
        for tag in tags {
            let dofs = self.essential_dofs(tag)?;
            local.with_array_mut(|values| {
                values.fill(0.0);
                for &i in dofs {
                    values[i] = 1.0;
                }
            })?;
            let mut indicator = free.global_vector()?;
            indicator.set(0.0)?;
            free.dm()
                .local_to_global(&local, InsertMode::Add, &mut indicator)?;
            indicator.with_array_mut(|values| {
                for v in values {
                    *v = if *v > 0.0 { 1.0 } else { 0.0 };
                }
            })?;
            indicators.push(indicator);
        }
        // A dof of several tags counts for the one listed last.
        let mut taken = free.global_vector()?;
        taken.set(0.0)?;
        let mut sums = vec![0.0; tags.len()];
        for (i, indicator) in indicators.iter_mut().enumerate().rev() {
            taken.with_array_mut(|taken| {
                indicator.with_array_mut(|values| {
                    for (v, t) in values.iter_mut().zip(taken.iter_mut()) {
                        if *t > 0.0 {
                            *v = 0.0;
                        } else if *v > 0.0 {
                            *t = 1.0;
                        }
                    }
                })
            })??;
            sums[i] = residual.dot(indicator)?;
        }
        Ok(sums)
    }

    /// The essential tags, in the order given, with the entries of local vectors each
    /// constrains (its dofs and those of its closure), sorted.
    pub(crate) fn essential(&self) -> &[(String, Vec<usize>)] {
        &self.shared.essential
    }

    /// The entries of local vectors which the essential tag `tag` constrains (its dofs, and
    /// those of its closure), sorted. An error if `tag` is not one of the essential tags.
    pub(crate) fn essential_dofs(&self, tag: &str) -> Result<&[usize]> {
        let essential = &self.shared.essential;
        match essential.iter().find(|(name, _)| name == tag) {
            Some((_, dofs)) => Ok(dofs),
            None => Err(PdeError::NotEssential {
                tag: tag.to_string(),
                essential: essential.iter().map(|(name, _)| name.clone()).collect(),
            }),
        }
    }

    /// The P1 field of the values `nodal` (one per entry of a local vector, in the order of
    /// [`Discretization::node_coordinates`]) at the quadrature points, in the layout of
    /// [`Discretization::quadrature_points`].
    ///
    /// Panics unless there is one value per node.
    pub fn p1_values(&self, nodal: &[f64]) -> Vec<f64> {
        let (q, nodes) = self.p1_layout(nodal);
        let (basis, cell_dofs) = (&self.shared.basis_values, &self.shared.cell_dofs);
        let mut values = Vec::with_capacity(self.shared.points.len());
        for dofs in cell_dofs.chunks_exact(nodes) {
            for k in 0..q {
                let phi = &basis[k * nodes..(k + 1) * nodes];
                values.push(phi.iter().zip(dofs).map(|(b, &d)| b * nodal[d]).sum());
            }
        }
        values
    }

    /// The gradient (per um) of the P1 field of the values `nodal` (see
    /// [`Discretization::p1_values`]) at the quadrature points: elementwise, constant in each
    /// cell (from the coordinates of its vertices, by the adjugate of the Jacobian), in the
    /// layout of [`Discretization::quadrature_points`]; z = 0 in 2D.
    ///
    /// Panics unless there is one value per node.
    pub fn p1_gradients(&self, nodal: &[f64]) -> Vec<[f64; 3]> {
        let (q, nodes) = self.p1_layout(nodal);
        let x = &self.shared.nodes;
        let mut gradients = Vec::with_capacity(self.shared.points.len());
        let (mut corners, mut values) = (Vec::with_capacity(nodes), Vec::with_capacity(nodes));
        for dofs in self.shared.cell_dofs.chunks_exact(nodes) {
            corners.clear();
            corners.extend(dofs.iter().map(|&d| x[d]));
            values.clear();
            values.extend(dofs.iter().map(|&d| nodal[d]));
            let g = Simplex::new(&corners).field_gradient(&values);
            gradients.extend(std::iter::repeat_n(g, q));
        }
        gradients
    }

    /// The quadrature points and the nodes of a cell, for [`Discretization::p1_values`]: the P1
    /// simplex's `dim + 1` nodes. Panics unless `nodal` has one value per node.
    fn p1_layout(&self, nodal: &[f64]) -> (usize, usize) {
        assert_eq!(
            nodal.len(),
            self.shared.nodes.len(),
            "one value per node of the discretization"
        );
        let q = self.points_per_cell();
        let nodes = self.shared.basis_values.len() / q.max(1);
        assert_eq!(nodes, self.shared.dim + 1, "a P1 simplex has dim + 1 nodes");
        (q, nodes)
    }
}

/// The area tags of `mesh` (of dimension `dim`, sorted by name), and for each local cell of `dm`
/// (a level of `mesh`, with its labels) the index of its area tag among them: of several, the
/// first.
fn area_tags(mesh: &Mesh, dm: &Dm, dim: usize) -> Result<(Vec<String>, Vec<Option<u32>>)> {
    let names: Vec<String> = mesh
        .tags()
        .iter()
        .filter(|tag| usize::from(tag.dim) == dim)
        .map(|tag| tag.name.clone())
        .collect();
    let cells = dm.height_stratum(0)?;
    let mut tags = vec![None; cells.len()];
    // The last written wins: the first by name.
    for (index, name) in names.iter().enumerate().rev() {
        let index = u32::try_from(index)
            .map_err(|_| PdeError::Unsupported(format!("{} area tags", names.len())))?;
        for value in dm.label_values(name)? {
            for point in dm.stratum_points(name, value)? {
                if cells.contains(&point) {
                    tags[(point - cells.start) as usize] = Some(index);
                }
            }
        }
    }
    Ok((names, tags))
}

/// The local dofs on the points the label `name` marks, and on their closure, sorted.
fn constrained_dofs(dm: &Dm, name: &str) -> Result<Vec<usize>> {
    let mut dofs = BTreeSet::new();
    for value in dm.label_values(name)? {
        for point in dm.stratum_points(name, value)? {
            for p in dm.closure(point)? {
                dofs.extend(dm.local_dofs(p)?);
            }
        }
    }
    Ok(dofs.into_iter().collect())
}

/// Makes every dof of the floating components of `dm` (a clone of the level `level`, with the
/// essential boundaries of the tags `tags`, before its section exists) essential: the components
/// of its cells without a point of the closure of a cell marked by one of `tags` (see
/// [`Discretization::pinned_hierarchy`]). Their number and area. Collective.
///
/// Errors (on every process): [`PdeError::Unsupported`] if no component has an essential dof,
/// or if the mesh has a tag of the name of the label which marks the floating cells.
fn pin_floating_components(level: &Dm, dm: &mut Dm, tags: &[&str]) -> Result<Floating> {
    let cells = level.height_stratum(0)?;
    let mut marked_points = HashSet::new();
    for &tag in tags {
        for value in dm.label_values(tag)? {
            marked_points.extend(dm.stratum_points(tag, value)?);
        }
    }
    let marked = cells
        .clone()
        .map(|cell| Ok(dm.closure(cell)?.iter().any(|p| marked_points.contains(p))))
        .collect::<Result<Vec<bool>>>()?;
    let components = components(level, &marked)?;
    let numbering = level.cell_numbering()?;
    // Each component counted once, on the process of its cell of the smallest number.
    let (mut count, mut floating_count, mut area) = (0, 0, 0.0);
    for ((c, &(name, has_essential)), &number) in components.iter().enumerate().zip(&numbering) {
        let first = name == i64::from(number);
        count += usize::from(first);
        if !has_essential {
            floating_count += usize::from(first);
            area += level.cell_volume(cells.start + c as petsc::Point)?;
        }
    }
    let comm = level.comm();
    let to_int = |n: usize| sys::PetscInt::try_from(n).unwrap_or(sys::PetscInt::MAX);
    let count = comm.sum_int(to_int(count))?;
    let floating_count = comm.sum_int(to_int(floating_count))?;
    let area = comm.sum_real(area)?;
    if floating_count == count {
        return Err(PdeError::Unsupported(format!(
            "no connected component of the mesh has a point of the essential tags ({}): the \
             solution is determined up to a constant on each",
            tags.join(", ")
        )));
    }
    if floating_count > 0 {
        if comm.max_int(dm.has_label(FLOATING_LABEL)?.into())? > 0 {
            return Err(PdeError::Unsupported(format!(
                "the mesh has a tag '{FLOATING_LABEL}', the name of the label of its floating \
                 components"
            )));
        }
        dm.create_label(FLOATING_LABEL)?;
        for (c, &(_, has_essential)) in components.iter().enumerate() {
            if !has_essential {
                dm.set_label_value(FLOATING_LABEL, cells.start + c as petsc::Point, 1)?;
            }
        }
        dm.add_essential_boundary(FLOATING_LABEL, FLOATING_LABEL, &[1], 0)?;
    }
    Ok(Floating {
        count: floating_count as usize,
        area,
    })
}

/// The libCEED H1 basis of the scalar element `fe` with `num_comp` components: the `PetscFE`
/// tabulation on PETSc's reference cell, with its nodes in closure order (the order of
/// `DMPlexGetLocalOffsets`).
fn basis_of(
    ceed: &Ceed,
    quadrature: &petsc::Quadrature,
    t: &petsc::Tabulation,
    num_comp: usize,
) -> Result<Basis> {
    let (q, p, dim) = (t.num_points, t.num_basis, t.dim);
    if t.num_comp != 1 || dim != quadrature.dim {
        return Err(PdeError::Unsupported(format!(
            "a basis of {} components in {dim}D on a quadrature in {}D",
            t.num_comp, quadrature.dim
        )));
    }
    // PETSc: values [q][p], derivatives [q][p][d], points [q][d]. libCEED: interp [q][p],
    // grad [d][q][p], q_ref [d][q].
    let mut grad = vec![0.0; dim * q * p];
    let mut q_ref = vec![0.0; dim * q];
    for d in 0..dim {
        for i in 0..q {
            for b in 0..p {
                grad[(d * q + i) * p + b] = t.derivatives[(i * p + b) * dim + d];
            }
            q_ref[d * q + i] = quadrature.points[i * dim + d];
        }
    }
    let topology = match dim {
        3 => ceed::Topology::Tetrahedron,
        _ => ceed::Topology::Triangle,
    };
    Ok(Basis::h1(
        ceed,
        topology,
        num_comp,
        p,
        q,
        &t.values,
        &grad,
        &q_ref,
        &quadrature.weights,
    )?)
}

/// The libCEED restriction of the cell offsets `offsets`, with `num_comp` components
/// interlaced.
fn restriction_of(ceed: &Ceed, offsets: &LocalOffsets, num_comp: usize) -> Result<ElemRestriction> {
    // PetscInt is 32 or 64 bits, depending on the PETSc build; CeedInt is 32 bits.
    #[allow(clippy::useless_conversion)]
    let indices = offsets
        .offsets
        .iter()
        .map(|&o| ceed::sys::CeedInt::try_from(o))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| PdeError::Unsupported("local vectors beyond 2^31 entries".to_string()))?;
    Ok(ElemRestriction::new(
        ceed,
        offsets.num_cells,
        offsets.cell_size,
        num_comp,
        1,
        offsets.local_size,
        &indices,
    )?)
}

/// [`PdeError::InvertedElement`] on every process if a cell has a non-positive Jacobian
/// determinant at a quadrature point: the cell of the smallest global number among them. Each
/// process checks the cells it owns. `q_data` holds the geometry of the `num_cells` local cells,
/// `geometry_size` components per point, `weights` are the quadrature weights. Collective.
fn check_orientation(
    dm: &Dm,
    q_data: &CVector,
    geometry_size: usize,
    weights: &[f64],
    num_cells: usize,
) -> Result<()> {
    let q = weights.len();
    let numbering = dm.cell_numbering()?;
    if numbering.len() != num_cells {
        return Err(PdeError::Unsupported(format!(
            "{} numbered cells for {num_cells} cells of the restriction",
            numbering.len()
        )));
    }
    // The first non-positive w det(J) of each cell, at [e][0][q].
    let local = q_data.with_array(|values| {
        values
            .chunks_exact(geometry_size * q)
            .zip(&numbering)
            // A cell owned by another process is numbered -(g + 1).
            .filter(|&(_, &number)| number >= 0)
            .filter_map(|(cell, &number)| {
                let i = cell[..q]
                    .iter()
                    .position(|&w_det| w_det <= 0.0 || w_det.is_nan())?;
                Some((number, cell[i] / weights[i]))
            })
            .min_by_key(|&(global, _)| global)
    })?;
    let comm = dm.comm();
    // The smallest global number of an inverted cell, as the maximum of its negation.
    let key = comm.max_int(local.map_or(sys::PetscInt::MIN, |(cell, _)| -cell))?;
    if key == sys::PetscInt::MIN {
        return Ok(());
    }
    let cell = -key;
    let det = match local {
        Some((c, det)) if c == cell => det,
        _ => 0.0,
    };
    Err(PdeError::InvertedElement {
        cell: i64::from(cell),
        det: comm.sum_real(det)?,
    })
}

#[cfg(test)]
mod tests {
    use ceed::{Ceed, DEFAULT_RESOURCE};
    use mesher::{GeneratedMesh, TetMesh};
    use petsc::Petsc;

    use super::*;

    /// The facets of the boundary of the unit cube (2^3 cubes of six tetrahedra): their outward
    /// normals add up to zero, their measures to the area of the six sides, and each normal is
    /// that of the side its vertices lie on, outward.
    #[test]
    fn boundary_facets_of_the_unit_cube() {
        let p = Petsc::init(&[]).unwrap();
        let sides = ["left", "right", "bottom", "top", "front", "back"];
        let cube = TetMesh::kuhn_box([0.0; 3], [1.0; 3], [2; 3], "domain", sides);
        let generated = (p.comm().rank() == 0).then_some(GeneratedMesh::Tetrahedra(cube));
        let mesh = Mesh::from_generated(&p, generated.as_ref(), 0).unwrap();
        let disc = Discretization::new(&mesh, 0, &Ceed::new(DEFAULT_RESOURCE).unwrap(), 1).unwrap();
        let facets = disc.boundary_facets();
        let nodes = disc.node_coordinates();
        let (mut sum, mut area) = ([0.0; 3], 0.0);
        for facet in facets {
            assert_eq!(facet.vertices().len(), 3);
            let n = facet.normal;
            let measure = n[0].hypot(n[1]).hypot(n[2]);
            // 2 x 2 squares of two triangles on each side.
            assert!((measure - 0.125).abs() < 1e-15, "{n:?}");
            let corners: Vec<[f64; 3]> = facet.vertices().iter().map(|&v| nodes[v]).collect();
            let axis = (0..3)
                .find(|&a| corners.iter().all(|x| x[a] == corners[0][a]))
                .expect("a facet of the boundary lies on a side");
            let outward = if corners[0][axis] == 0.0 { -1.0 } else { 1.0 };
            for (c, &value) in n.iter().enumerate() {
                let expected = if c == axis { outward * measure } else { 0.0 };
                assert!((value - expected).abs() < 1e-15, "{n:?} on axis {axis}");
            }
            for (s, v) in sum.iter_mut().zip(n) {
                *s += v;
            }
            area += measure;
        }
        let comm = disc.dm().comm();
        let area = comm.sum_real(area).unwrap();
        assert!((area - 6.0).abs() < 1e-13, "{area}");
        for s in sum {
            assert!(comm.sum_real(s).unwrap().abs() < 1e-13, "{sum:?}");
        }
    }
}

#[cfg(test)]
mod geometry_tests;
