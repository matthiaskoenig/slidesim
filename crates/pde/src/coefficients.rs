//! Coefficients at the quadrature points of a [`Discretization`]: the values of the coefficients
//! of a study ([`coefficient_values`]), and the data of the [`crate::Transport`] operator
//! ([`PointData`]).

use std::cell::OnceCell;

use ceed::{CVector, Ceed};
use contracts::Coefficient;
use maps::{Map, MapError, MapRef, Maps};
use petsc::sys::PetscInt;

use crate::qfunctions::kernels;
use crate::{Discretization, PdeError, Result};

/// The values of the coefficient `c` at the quadrature points of the local cells of `disc`, in
/// the layout of [`Discretization::quadrature_points`]: the constant itself, or the table
/// evaluated at the value of its map there ([`Coefficient::eval`]): of a raster its sample
/// ([`maps::Map::sample`], in 2D only), of a vertex map its P1 field
/// ([`Discretization::p1_values`] of its values at the nodes). `maps` holds the map of a table,
/// read for the cells of this process. Collective.
///
/// Errors (on every process): [`PdeError::Map`] if the map of a table is not in `maps`, is a
/// raster on a mesh of dimension 3 (a raster is a 2D image), or a point is outside a raster or
/// on a no-value pixel. The message is the error of the first
/// such point of the lowest process which has one: the map, the point and the area tag of its
/// cell ([`Discretization::cell_area_tag`]); and the number of points which fail, on all
/// processes.
pub fn coefficient_values(disc: &Discretization, c: &Coefficient, maps: &Maps) -> Result<Vec<f64>> {
    match c {
        Coefficient::Constant(value) => Ok(vec![*value; disc.num_quadrature_points()]),
        Coefficient::Table(table) => map_values(
            disc,
            &table.map,
            maps,
            f64::NAN,
            |map, x| map.sample(x).map(|value| c.eval(value)),
            |nodal| {
                disc.p1_values(nodal)
                    .into_iter()
                    .map(|value| c.eval(value))
                    .collect()
            },
        ),
    }
}

/// The gradient (per um) of the map `id` at the quadrature points of the local cells of `disc`
/// (z = 0 in 2D): of a raster its gradient there ([`maps::Map::gradient`]), of a vertex map the
/// elementwise gradient of its P1 field ([`Discretization::p1_gradients`]). `maps` holds the map,
/// read for the cells of this process. Collective.
///
/// Errors (on every process): [`PdeError::Map`] as for [`coefficient_values`].
pub(crate) fn map_gradients(disc: &Discretization, id: &str, maps: &Maps) -> Result<Vec<[f64; 3]>> {
    map_values(
        disc,
        id,
        maps,
        [f64::NAN; 3],
        |map, x| map.gradient(x).map(|[gx, gy]| [gx, gy, 0.0]),
        |nodal| disc.p1_gradients(nodal),
    )
}

/// Of the map `id` at the quadrature points of the local cells of `disc`: of a raster
/// `raster(map, [x, y])` at each point, with `failed` at the points where it fails; of a vertex
/// map `vertices` of its values at the nodes of `disc` (their coordinates of the dimension of the
/// mesh). Collective.
///
/// Errors (on every process): [`PdeError::Map`] if the map is not in `maps` (on any process), is
/// a raster on a mesh of dimension 3, or `raster` fails at a point of any process: the error of
/// the first such point of the lowest process which has one, with the area tag of its cell, and
/// the number of points which fail on all processes.
fn map_values<T: Copy>(
    disc: &Discretization,
    id: &str,
    maps: &Maps,
    failed: T,
    raster: impl Fn(&Map, [f64; 2]) -> Result<T, MapError>,
    vertices: impl FnOnce(&[f64]) -> Vec<T>,
) -> Result<Vec<T>> {
    let comm = disc.dm().comm();
    let map = maps.get(id);
    // A map one process lacks: the processes read the same maps, so all lack it.
    let missing = comm.max_int(map.is_err().into())? > 0;
    let map = match map {
        Ok(map) if !missing => map,
        Ok(_) => {
            return Err(PdeError::Map {
                message: format!("map '{id}' is missing on another process"),
            });
        }
        Err(e) => {
            return Err(PdeError::Map {
                message: e.to_string(),
            });
        }
    };

    let dim = disc.dimension();
    // The same kind of map on every process.
    let map = match map {
        MapRef::Raster(_) if dim == 3 => {
            return Err(PdeError::Map {
                message: format!("the raster map '{id}' is 2D, the mesh is 3D"),
            });
        }
        MapRef::Raster(map) => map,
        // No point fails.
        MapRef::Vertices(map) => {
            let nodal: Vec<f64> = disc
                .node_coordinates()
                .iter()
                .map(|x| map.value(&x[..dim]))
                .collect();
            return Ok(vertices(&nodal));
        }
    };
    let points = disc.quadrature_points();
    let q = disc.points_per_cell();
    let mut values = Vec::with_capacity(points.len());
    // The first point which fails, and the number of them.
    let mut first: Option<(usize, MapError)> = None;
    let mut failing: usize = 0;
    for (i, &[x, y, _]) in points.iter().enumerate() {
        match raster(map, [x, y]) {
            Ok(value) => values.push(value),
            Err(e) => {
                values.push(failed);
                failing += 1;
                first.get_or_insert((i, e));
            }
        }
    }
    let failure = first.map(|(i, e)| {
        let tag = disc.cell_area_tag_index(i / q);
        PointFailure::new(e, tag)
    });
    match PointFailure::reduce(failure, failing, &comm)? {
        None => Ok(values),
        Some((failure, count)) => Err(failure.into_error(id, disc, count)),
    }
}

/// A map error at a point, in numbers which travel between processes by reductions.
#[derive(Debug, Clone, Copy, PartialEq)]
struct PointFailure {
    /// 1: outside the raster, 2: a no-value pixel.
    kind: PetscInt,
    x: [f64; 2],
    /// The index of the area tag of the cell (see [`Discretization::cell_area_tag_index`]), or
    /// -1.
    tag: PetscInt,
}

const OUTSIDE: PetscInt = 1;
const NO_VALUE: PetscInt = 2;

impl PointFailure {
    fn new(e: MapError, tag: Option<usize>) -> PointFailure {
        let (kind, x) = match e {
            MapError::Outside { x, .. } => (OUTSIDE, x),
            MapError::NoValue { x, .. } => (NO_VALUE, x),
            // Sampling fails at a point, nothing else (and without a point, NaN).
            _ => (OUTSIDE, [f64::NAN; 2]),
        };
        let tag = tag.and_then(|t| PetscInt::try_from(t).ok()).unwrap_or(-1);
        PointFailure { kind, x, tag }
    }

    /// The failure of the lowest process which has one, with the number of points which fail on
    /// all processes (`failing` on this one); `None` on every process if none fails.
    /// Collective.
    fn reduce(
        local: Option<PointFailure>,
        failing: usize,
        comm: &petsc::Comm,
    ) -> Result<Option<(PointFailure, usize)>> {
        let rank = PetscInt::try_from(comm.rank()).expect("a rank is a PETSc integer");
        // The lowest rank which fails, as the maximum of its negation.
        let key = comm.max_int(if local.is_some() {
            -rank
        } else {
            PetscInt::MIN
        })?;
        if key == PetscInt::MIN {
            return Ok(None);
        }
        let mine = if -key == rank { local } else { None };
        // Every other process adds nothing: 0 to the integers, 0.0 to the coordinates.
        let failure = mine.unwrap_or(PointFailure {
            kind: 0,
            x: [0.0; 2],
            tag: -1,
        });
        let count = PetscInt::try_from(failing).unwrap_or(PetscInt::MAX);
        let failure = PointFailure {
            kind: comm.max_int(failure.kind)?,
            x: [comm.sum_real(failure.x[0])?, comm.sum_real(failure.x[1])?],
            tag: comm.max_int(failure.tag)?,
        };
        let count = comm.sum_int(count)?;
        Ok(Some((
            failure,
            usize::try_from(count).unwrap_or(usize::MAX),
        )))
    }

    /// The error of the failure at a point of `disc`, of the map `map`, with `count` points which
    /// fail in all.
    fn into_error(self, map: &str, disc: &Discretization, count: usize) -> PdeError {
        let error = if self.kind == NO_VALUE {
            MapError::NoValue {
                map: map.to_string(),
                x: self.x,
            }
        } else {
            MapError::Outside {
                map: map.to_string(),
                x: self.x,
            }
        };
        let tag = usize::try_from(self.tag)
            .ok()
            .and_then(|t| disc.shared().area_tags.get(t))
            .map_or_else(
                || "in a cell without area tag".to_string(),
                |t| format!("in area tag '{t}'"),
            );
        let points = if count == 1 { "point" } else { "points" };
        PdeError::Map {
            message: format!(
                "{error}, {tag}; the map fails at {count} quadrature {points} of the mesh"
            ),
        }
    }
}

/// The coefficients of the [`crate::Transport`] operator at the quadrature points of a
/// discretization, in the layout of [`Discretization::quadrature_points`]:
///
/// - `mass`: the factor of `u_t`, for example the porosity `phi`;
/// - `reaction`: the factor of `u`, for example `phi k` for the decay rate `k` (1/s), which the
///   operator lumps (see [`crate::Transport`]);
/// - `diffusion`: the symmetric diffusion tensor `D` as `[D00, D01, D02, D11, D12, D22]`, for
///   example `phi d I` (um^2/s); in 2D the entries with z are not read;
/// - `velocity` (um/s): for advection, zero unless set ([`PointData::with_velocity`]); in 2D its
///   z component is not read.
///
/// The operators of a discretization may share it (as an `Rc`): they share the copy libCEED
/// reads too, packed for the dimension of the discretization: 2D `[m, D00, D01, D11, u0, u1]`,
/// 3D `[m, D00, D01, D02, D11, D12, D22, u0, u1, u2]` per point.
#[derive(Debug)]
pub struct PointData {
    mass: Vec<f64>,
    reaction: Vec<f64>,
    diffusion: Vec<[f64; 6]>,
    velocity: Vec<[f64; 3]>,
    /// The backflow term on the boundary, lumped: entries `(i, value)` of the diagonal, `i` an
    /// entry of local vectors.
    backflow: Vec<(usize, f64)>,
    /// The values as libCEED reads them, its context and the dimension they are packed for:
    /// made by the first operator.
    packed: OnceCell<(Ceed, usize, CVector)>,
}

impl PointData {
    /// The data of the coefficients `mass`, `reaction` and `diffusion` (see [`PointData`]), one
    /// value per point, without velocity.
    ///
    /// Panics unless the three have the same length.
    pub fn new(mass: Vec<f64>, reaction: Vec<f64>, diffusion: Vec<[f64; 6]>) -> PointData {
        let n = mass.len();
        assert!(
            reaction.len() == n && diffusion.len() == n,
            "point data of different lengths: mass {n}, reaction {}, diffusion {}",
            reaction.len(),
            diffusion.len()
        );
        PointData {
            mass,
            reaction,
            diffusion,
            velocity: vec![[0.0; 3]; n],
            backflow: Vec::new(),
            packed: OnceCell::new(),
        }
    }

    /// The data of an isotropic diffusion coefficient: the tensor `diffusion I` at each point
    /// of `disc`, with `mass` and `reaction` (see [`PointData::new`]).
    ///
    /// Panics unless each has one value per quadrature point of `disc`.
    pub fn isotropic(
        disc: &Discretization,
        mass: &[f64],
        reaction: &[f64],
        diffusion: &[f64],
    ) -> PointData {
        let n = disc.num_quadrature_points();
        assert!(
            mass.len() == n && reaction.len() == n && diffusion.len() == n,
            "point data of lengths {}, {}, {} for {n} quadrature points",
            mass.len(),
            reaction.len(),
            diffusion.len()
        );
        let diffusion = diffusion
            .iter()
            .map(|&d| [d, 0.0, 0.0, d, 0.0, d])
            .collect();
        PointData::new(mass.to_vec(), reaction.to_vec(), diffusion)
    }

    /// The data with the velocity `velocity` (um/s) at the points: the Galerkin form of
    /// advection.
    ///
    /// Panics unless it has one value per point.
    pub fn with_velocity(mut self, velocity: Vec<[f64; 3]>) -> PointData {
        assert_eq!(velocity.len(), self.len(), "velocities for the points");
        self.velocity = velocity;
        self.packed = OnceCell::new();
        self
    }

    /// The data with the backflow term on the boundary of `disc` (2D): on every edge of the
    /// boundary of the domain which no tag of `dirichlet` marks, `int (u . n)^- c v` with
    /// `(u . n)^- = max(0, -u . n)`, by the two Gauss points of the edge, so that no advective
    /// flux enters where the flow comes back in through a boundary without a condition (the
    /// advective form has no boundary term otherwise: free outflow where `u . n > 0`).
    /// `edge_velocity` holds the velocity at the Gauss points of each edge of the boundary,
    /// sorted by edge ([`crate::Flow::edge_velocity`] of the level of `disc`). The term is
    /// lumped, the row sums of its entries on the diagonal (an absorbing term, which keeps the
    /// operator an M-matrix, see [`crate::Transport`]), and is part of the steady terms of a
    /// [`crate::Transport`] operator of the data (and of its Jacobian). Collective.
    ///
    /// Errors (on every process): [`PdeError::Unsupported`] if an edge of the boundary has no
    /// velocity in `edge_velocity` (the flow of another mesh).
    pub fn with_backflow(
        mut self,
        disc: &Discretization,
        edge_velocity: &[(petsc::Point, [[f64; 2]; 2])],
        dirichlet: &[&str],
    ) -> Result<PointData> {
        let dm = disc.dm();
        let mut fixed = std::collections::BTreeSet::new();
        for tag in dirichlet {
            for value in dm.label_values(tag)? {
                fixed.extend(dm.stratum_points(tag, value)?);
            }
        }
        let mut entries = Vec::new();
        let mut missing = false;
        for edge in disc.boundary_facets()? {
            if fixed.contains(&edge.point) {
                continue;
            }
            let Ok(k) = edge_velocity.binary_search_by_key(&edge.point, |(p, _)| *p) else {
                missing = true;
                continue;
            };
            let &[a, b] = edge.vertices() else {
                return Err(PdeError::Unsupported(
                    "the backflow term on facets other than edges".to_string(),
                ));
            };
            let velocity = edge_velocity[k].1;
            for (s, u) in crate::discretization::EDGE_GAUSS.iter().zip(velocity) {
                // `normal` has the length of the edge, the Gauss weight is 1/2.
                let back = (-(u[0] * edge.normal[0] + u[1] * edge.normal[1])).max(0.0) * 0.5;
                if back == 0.0 {
                    continue;
                }
                // The row sums of `back int N_i N_j` by the Gauss point: `back N_i`.
                let shape = [1.0 - s, *s];
                for (i, a) in [a, b].into_iter().zip(shape) {
                    entries.push((i, back * a));
                }
            }
        }
        if dm.comm().max_int(missing.into())? > 0 {
            return Err(PdeError::Unsupported(
                "an edge of the boundary without the velocity of the flow (a flow of another \
                 mesh)"
                    .to_string(),
            ));
        }
        self.backflow = entries;
        Ok(self)
    }

    /// The entries `(i, value)` of the diagonal of the lumped backflow term, `i` an entry of
    /// local vectors (see [`PointData::with_backflow`]); none without it.
    pub fn backflow(&self) -> &[(usize, f64)] {
        &self.backflow
    }

    /// The number of points.
    pub fn len(&self) -> usize {
        self.mass.len()
    }

    /// Whether there are no points (a process without cells).
    pub fn is_empty(&self) -> bool {
        self.mass.is_empty()
    }

    /// The factor of `u_t` at the points.
    pub fn mass(&self) -> &[f64] {
        &self.mass
    }

    /// The factor of `u` at the points.
    pub fn reaction(&self) -> &[f64] {
        &self.reaction
    }

    /// The diffusion tensor at the points, `[D00, D01, D02, D11, D12, D22]`.
    pub fn diffusion(&self) -> &[[f64; 6]] {
        &self.diffusion
    }

    /// The velocity at the points.
    pub fn velocity(&self) -> &[[f64; 3]] {
        &self.velocity
    }

    /// Calls `f` with the values as `Transport<dim>D` reads them (`TRANSPORT_DATA_<dim>D_SIZE`
    /// components per point, see [`PointData`], in the layout `[cell][component][point]` of the
    /// strided restrictions of the discretization) for cells of `q` points of a discretization
    /// of dimension `dim`, on `ceed`. They are made once, on the libCEED context of the first
    /// call, and shared by the operators (libCEED keeps a reference to the vector of an operator
    /// field); a call with another context or dimension gets a copy of its own.
    pub(crate) fn with_packed<R>(
        &self,
        ceed: &Ceed,
        q: usize,
        dim: usize,
        f: impl FnOnce(&CVector) -> Result<R>,
    ) -> Result<R> {
        match self.packed.get() {
            Some((on, d, packed)) if on.as_raw() == ceed.as_raw() && *d == dim => f(packed),
            Some(_) => f(&self.pack(ceed, q, dim)?),
            None => {
                let packed = self.pack(ceed, q, dim)?;
                let (_, _, packed) = self.packed.get_or_init(|| (ceed.clone(), dim, packed));
                f(packed)
            }
        }
    }

    fn pack(&self, ceed: &Ceed, q: usize, dim: usize) -> Result<CVector> {
        let n = self.len();
        if q == 0 || !n.is_multiple_of(q) {
            return Err(PdeError::Unsupported(format!(
                "point data of {n} points for cells of {q} points"
            )));
        }
        // The entries of the upper triangle of D, row by row, as indices of `[D00, D01, D02,
        // D11, D12, D22]`: of row `i` from column `i` on.
        let tensor: Vec<usize> = (0..dim)
            .flat_map(|i| (i..dim).map(move |j| i * (5 - i) / 2 + j))
            .collect();
        let size = kernels(dim).data_size;
        debug_assert_eq!(
            size,
            1 + tensor.len() + dim,
            "the point data of transport.h"
        );
        let mut values = vec![0.0; n * size];
        for (cell, out) in values.chunks_exact_mut(size * q).enumerate() {
            for i in 0..q {
                let p = cell * q + i;
                let point = std::iter::once(self.mass[p])
                    .chain(tensor.iter().map(|&k| self.diffusion[p][k]))
                    .chain(self.velocity[p][..dim].iter().copied());
                for (component, value) in point.enumerate() {
                    out[component * q + i] = value;
                }
            }
        }
        Ok(CVector::from_slice(ceed, &values)?)
    }
}
