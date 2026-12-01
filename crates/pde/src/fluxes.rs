//! Equilibrated facet fluxes of a P1 Darcy pressure, and their lowest-order Raviart-Thomas
//! velocity, in 2D (facets are edges) and in 3D (facets are triangles).
//!
//! The P1 Darcy velocity `u_h = -D grad p_h` (`D = K / mu`) is not conservative: its normal
//! component jumps between the cells. The fluxes here are, as in the equilibration of Ladeveze
//! and of Ainsworth and Oden (and the conservative flux of Larson and Niklasson 2004), consistent
//! with the residual of the discrete equations, vertex patch by vertex patch.
//!
//! For a cell `K` and a vertex `z` of it, with `v_z` the P1 function of `z`, the residual of the
//! equation `div u = f` tested with `v_z` on `K` is
//!
//! `r_K(z) = int_K f v_z - int_K D grad p_h . grad v_z`
//!
//! (by the quadrature of the discretization, as the operator of the pressure takes it). The flux
//! through a facet `F` is the sum of its moments, one per vertex of the facet:
//! `F_F = sum over the vertices z of F of mu_(F,z)`, and the moments of each vertex `z` satisfy,
//! for every cell `K` around `z`,
//!
//! `sum over the dim facets F of K at z of mu_(F,z) (out of K) = r_K(z)`.
//!
//! Summed over the vertices of `K` (`sum v_z = 1`, `sum grad v_z = 0`), the fluxes out of `K`
//! add up to `int_K f`: zero for the Darcy problem, which has no sources.
//!
//! The equations of a vertex `z` involve only the facets at it: they live on the graph of its
//! patch, whose nodes are the cells `K_1..K_n` around `z` (sorted by their global numbers) and
//! whose links are the facets at `z`. The unknowns are one moment per inner facet at `z` (two
//! cells, oriented from the cell of the smaller global number to the other), and one per facet
//! of the boundary at `z` through which the flow of the pressure tag of `z` leaves ("free", see
//! below); every other facet of the boundary at `z` carries no flow (a moment of exactly zero).
//! With `B` the incidence of the graph (`+1` where a moment leaves a cell, `-1` where it enters;
//! a free facet `+1` at its cell), the equations are `B mu = r`. Of their solutions the one
//! closest to the targets `t` is taken, in the least squares sense: the target of a facet of a
//! cell is `(u_K . N_F) / dim` with `u_K` the cell mean of the primal velocity and `N_F` the
//! outward normal of the measure of the facet; of an inner facet the mean of the targets of its
//! two cells, in its orientation. So
//!
//! `mu = t + B^T lambda`, `B B^T lambda = r - B t`,
//!
//! with the graph Laplacian `L = B B^T` (plus one on the diagonal per free facet of a cell),
//! factored by Cholesky. The pressure tag of `z`, `T`, is the last listed which marks a point of
//! the star of `z` (`z`, the edges and facets at it, or its cells), as its Dirichlet value; its
//! residual is the flow through the tag at it ([`crate::Flow::tag_flows`]), which leaves through
//! the facets of the boundary at `z` that count for `T` (the last listed tag which marks them:
//! a facet also marked by a later tag is not free). Without a free facet (an inner vertex, or a
//! vertex of walls without pressure condition), `L` is singular (the constants): the equations
//! hold when the residual of the vertex `sum_K r_K(z)` is zero, which the discrete equation says
//! up to the residual of the solve; `lambda` of `K_1` is fixed to zero, its row and column
//! dropped, so that `K_1` takes the residual of the vertex (rounding, after the iterative
//! refinement of the pressure solve, [`crate::Flow`]).
//!
//! In 2D, where the patch is a chain or a cycle of cells around `z`, this is the projection of
//! the targets onto the same affine set as the sweep around the vertex before it (one solution
//! with one free end of a chain, one constant to choose with two free ends or around a cycle):
//! the moments are the same up to rounding, except that where no facet is free the residual of
//! the vertex is now taken by `K_1`, the cell of the smallest global number, where the sweep left
//! it in the last cell it walked.
//!
//! Errors: a vertex with a pressure tag and no free facet (the tag marks a point inside the
//! domain), and a vertex whose cells are not connected through their facets at it (where the
//! boundary touches itself: [`mesh::Mesh::load`] splits such vertices of 2D meshes, one per fan
//! of cells, but not those of 3D meshes).
//!
//! Hence the flux through a facet of a wall is zero, exactly, and the fluxes through the facets
//! of a pressure tag add up to its flow from the residual. The sums which make `B t` and `L` are
//! taken in a fixed order (per cell in the order of its cone, the cells and the unknowns ordered
//! by the global numbers of their cells, never by local point numbers), so that every process
//! which solves a patch gets the same moments, bit for bit.
//!
//! Processes: the patch of a vertex at the boundary of the part of a process has cells of other
//! processes. Each process solves the patches of the vertices of its cells on the level
//! distributed with an overlap of one cell ([`petsc::Dm::distribute_overlap`]), which holds every
//! cell around them, with the data of the cells of other processes (their residuals, targets and
//! global numbers) broadcast from their processes. A process keeps the moments of its own cells.
//!
//! The velocity of the fluxes is the lowest-order Raviart-Thomas field of each cell,
//! `u(x) = sum_F F_F (x - x_F) / (dim |K|)`, with `F_F` the flux out of `K` through its facet `F`
//! and `x_F` the vertex opposite `F`: its normal component is `F_F / |F|` on `F`, the same from
//! both cells, and its divergence the sum of the fluxes over `|K|`.

use std::collections::BTreeSet;
use std::ops::Range;

use petsc::{Comm, Dm, Point, Vector};

use crate::components::Overlap;
use crate::simplex::Simplex;
use crate::{Discretization, PdeError, Result};

/// The equilibrated fluxes of a level, and the geometry of its local cells for their
/// Raviart-Thomas velocity.
#[derive(Debug)]
pub(crate) struct Fluxes {
    /// Per local cell, the fluxes out of it through the facets of its cone, in order (the
    /// fourth 0 in 2D).
    cells: Vec<[f64; 4]>,
    /// Per local cell, the vertex opposite each facet of its cone, and `dim` times its measure.
    geometry: Vec<([[f64; 3]; 4], f64)>,
    /// The flux out of the domain through each facet of the boundary on this process, sorted by
    /// facet.
    boundary: Vec<(Point, f64)>,
}

/// The number of values of a [`Record`].
const RECORD: usize = 9;

/// What a patch needs of a cell, as broadcast to other processes: its global number at 0; the
/// residual `r_K(z)` of each of its vertices (in the order of its closure) at `1 + i`; the target
/// of the moments out of it through each facet of its cone at `5 + f`.
type Record = [f64; RECORD];

/// A cell of a DM by its points: the facets of its cone, its vertices in the order of its
/// closure, and the vertices of each facet among them, in the order of the closure of the facet.
struct Topology {
    facets: [Point; 4],
    vertices: [Point; 4],
    /// Of facet `f`, the indices in `vertices` of its `dim` vertices.
    facet_vertices: [[usize; 3]; 4],
    /// Of facet `f`, the index in `vertices` of the vertex opposite it.
    opposite: [usize; 4],
}

impl Topology {
    /// The cell `cell` of `dm` (of dimension `dim`, whose vertices are `vertices`).
    ///
    /// Errors: [`PdeError::Unsupported`] unless it is a simplex: `dim + 1` facets of `dim`
    /// vertices each, of `dim + 1` vertices in all.
    fn new(dm: &Dm, cell: Point, vertices: &Range<Point>, dim: usize) -> Result<Topology> {
        let not_simplex = || {
            PdeError::Unsupported(format!(
                "cell {cell}, which is not a simplex of dimension {dim}, for the conservative flux"
            ))
        };
        let closure_vertices = |point: Point| -> Result<Vec<Point>> {
            Ok(dm
                .closure(point)?
                .into_iter()
                .filter(|p| vertices.contains(p))
                .collect())
        };
        let cone = dm.cone(cell)?;
        let corners = closure_vertices(cell)?;
        if cone.len() != dim + 1 || corners.len() != dim + 1 {
            return Err(not_simplex());
        }
        let mut topology = Topology {
            facets: [0; 4],
            vertices: [0; 4],
            facet_vertices: [[0; 3]; 4],
            opposite: [0; 4],
        };
        topology.facets[..=dim].copy_from_slice(&cone);
        topology.vertices[..=dim].copy_from_slice(&corners);
        for (f, &facet) in cone.iter().enumerate() {
            let on = closure_vertices(facet)?;
            if on.len() != dim {
                return Err(not_simplex());
            }
            for (j, v) in on.iter().enumerate() {
                topology.facet_vertices[f][j] = corners
                    .iter()
                    .position(|c| c == v)
                    .ok_or_else(not_simplex)?;
            }
            let on = &topology.facet_vertices[f][..dim];
            let mut off = (0..=dim).filter(|i| !on.contains(i));
            let (Some(opposite), None) = (off.next(), off.next()) else {
                return Err(not_simplex());
            };
            topology.opposite[f] = opposite;
        }
        Ok(topology)
    }
}

impl Fluxes {
    /// The equilibrated fluxes on the level of `disc` (with the pressure tags `tags`, in the
    /// order listed, essential) of the pressure `pressure` (a local vector of `disc`, with its
    /// Dirichlet values), for the diffusion tensors `diffusion` (`[D00, D01, D02, D11, D12,
    /// D22]`, whose entries with z are zero in 2D) and the source `source` at the quadrature
    /// points of `disc`. Collective.
    ///
    /// Errors (on every process): [`PdeError::Unsupported`] for a vertex with a pressure
    /// condition whose flow cannot leave through a facet of the boundary of its tag (a pressure
    /// tag on facets inside the domain, on cells, or on vertices or edges alone), naming the tag,
    /// for a vertex whose cells are not connected through their facets at it (where the boundary
    /// touches itself), for a facet of more than two cells, or for a cell which is not a simplex;
    /// a [`PdeError::Petsc`] of one process on every process, the same.
    pub(crate) fn equilibrate(
        disc: &Discretization,
        diffusion: &[[f64; 6]],
        source: &[f64],
        pressure: &Vector,
        tags: &[&str],
    ) -> Result<Fluxes> {
        let dm = disc.dm();
        let dim = disc.dimension();
        let cells = dm.height_stratum(0)?;
        let vertices = dm.depth_stratum(0)?;
        let q = disc.points_per_cell();
        let nodes = disc.node_coordinates();
        let points = disc.quadrature_points();
        let weights = disc.quadrature_weights();
        let numbering = dm.cell_numbering()?;

        // The cells of this process alone: an error of one process is that of all before the
        // collectives of the patches.
        let mine = || -> Result<_> {
            let p = pressure.with_array(<[f64]>::to_vec)?;
            let mut local = Vec::with_capacity(cells.len());
            let mut geometry = Vec::with_capacity(cells.len());
            let mut records = Vec::with_capacity(cells.len());
            for (c, cell) in cells.clone().enumerate() {
                let topology = Topology::new(dm, cell, &vertices, dim)?;
                let mut x = [[0.0; 3]; 4];
                let mut pz = [0.0; 4];
                for i in 0..=dim {
                    let dof = dm.local_dofs(topology.vertices[i])?.start;
                    x[i] = nodes[dof];
                    pz[i] = p[dof];
                }
                let simplex = Simplex::new(&x[..=dim]);
                let grad_p = simplex.field_gradient(&pz[..=dim]);
                let mut grad_v = [[0.0; 3]; 4];
                for (i, g) in grad_v.iter_mut().enumerate().take(dim + 1) {
                    *g = simplex.gradient(i);
                }
                // The residuals of the vertices and the cell mean of the primal velocity.
                let mut residual = [0.0; 4];
                let mut mean = [0.0; 3];
                let mut volume = 0.0;
                for k in c * q..(c + 1) * q {
                    let flux = tensor_times(&diffusion[k], grad_p);
                    let w = weights[k];
                    for (i, r) in residual.iter_mut().enumerate().take(dim + 1) {
                        let g = grad_v[i];
                        let value = 1.0 + dot(g, [0, 1, 2].map(|a| points[k][a] - x[i][a]));
                        *r += w * (source[k] * value - dot(flux, g));
                    }
                    for (m, f) in mean.iter_mut().zip(flux) {
                        *m -= w * f;
                    }
                    volume += w;
                }
                let mean = mean.map(|m| m / volume);
                let mut record = [0.0; RECORD];
                record[0] = numbering[c] as f64;
                record[1..=dim + 1].copy_from_slice(&residual[..=dim]);
                let mut opposite = [[0.0; 3]; 4];
                for f in 0..=dim {
                    let normal = simplex.facet_normal(topology.opposite[f]);
                    record[5 + f] = dot(mean, normal) / dim as f64;
                    opposite[f] = x[topology.opposite[f]];
                }
                records.push(record);
                geometry.push((opposite, dim as f64 * simplex.measure()));
                local.push(topology);
            }
            Ok((local, geometry, records))
        };
        let (local, geometry, records) = agree(&dm.comm(), mine())?;

        let patches = Patches::new(dm, dim, &records, tags)?;
        let moments = patches.solve()?;
        // The flux through a facet: the sum of its moments, in the order of its vertices.
        let fluxes: Vec<[f64; 4]> = moments
            .iter()
            .map(|m| {
                let mut f = [0.0; 4];
                for (f, m) in f.iter_mut().zip(m).take(dim + 1) {
                    *f = m[1..dim].iter().fold(m[0], |s, v| s + v);
                }
                f
            })
            .collect();

        // The facets of the boundary from their cells: the flux out of the cell is the flux out
        // of the domain.
        let mut boundary = Vec::new();
        for facet in disc.boundary_facets()? {
            let f = local[facet.cell]
                .facets
                .iter()
                .position(|&p| p == facet.point)
                .expect("a facet of the boundary is in the cone of its cell");
            boundary.push((facet.point, fluxes[facet.cell][f]));
        }
        boundary.sort_unstable_by_key(|(point, _)| *point);
        Ok(Fluxes {
            cells: fluxes,
            geometry,
            boundary,
        })
    }

    /// The fluxes out of each local cell through the facets of its cone, in order (see
    /// [`crate::Flow::cell_fluxes`]).
    pub(crate) fn cells(&self) -> &[[f64; 4]] {
        &self.cells
    }

    /// The flux out of the domain through each facet of the boundary on this process, sorted by
    /// facet (see [`crate::Flow::boundary_fluxes`]).
    pub(crate) fn boundary(&self) -> &[(Point, f64)] {
        &self.boundary
    }

    /// The Raviart-Thomas velocity of local cell `cell` at `x`.
    fn velocity_at(&self, cell: usize, x: [f64; 3]) -> [f64; 3] {
        let (opposite, scale) = &self.geometry[cell];
        let mut u = [0.0; 3];
        for (f, o) in self.cells[cell].iter().zip(opposite) {
            for c in 0..3 {
                u[c] += f * (x[c] - o[c]) / scale;
            }
        }
        u
    }

    /// The Raviart-Thomas velocity at the quadrature points of `disc` (of the level of the
    /// fluxes), in the layout of [`Discretization::quadrature_points`] (z = 0 in 2D).
    pub(crate) fn velocity(&self, disc: &Discretization) -> Vec<[f64; 3]> {
        let q = disc.points_per_cell();
        disc.quadrature_points()
            .iter()
            .enumerate()
            .map(|(k, &x)| self.velocity_at(k / q, x))
            .collect()
    }
}

/// The first error of the processes of `comm`, on every process: `local` where no process has
/// one, else the error of the lowest process with one, the same variant and text on every process
/// (a [`PdeError::Unsupported`] and a [`PdeError::Petsc`] as they are, any other error as its
/// message in a [`PdeError::Unsupported`]). Collective.
fn agree<T>(comm: &Comm, local: Result<T>) -> Result<T> {
    let (size, rank) = (comm.size(), comm.rank());
    // The lowest failing process has the largest `size - rank`.
    let first = comm.max_int(if local.is_err() {
        (size - rank) as petsc::sys::PetscInt
    } else {
        0
    })?;
    if first == 0 {
        return local;
    }
    let root = size - first as usize;
    // The error of the root as bytes: the PETSc error code (`i32::MIN` for an unsupported
    // one), then the message. Every process takes the error from them, the root too.
    let mut bytes = match &local {
        Err(e) if rank == root => {
            let (code, message) = match e {
                PdeError::Petsc(e) => (e.code, e.message.clone()),
                PdeError::Unsupported(message) => (i32::MIN, message.clone()),
                e => (i32::MIN, e.to_string()),
            };
            [&code.to_le_bytes()[..], message.as_bytes()].concat()
        }
        _ => Vec::new(),
    };
    comm.broadcast_bytes(root, &mut bytes)?;
    let (code, message) = bytes.split_at(size_of::<i32>());
    let code = i32::from_le_bytes(code.try_into().expect("4 bytes"));
    let message = String::from_utf8_lossy(message).into_owned();
    Err(if code == i32::MIN {
        PdeError::Unsupported(message)
    } else {
        PdeError::Petsc(petsc::Error { code, message })
    })
}

/// `D g` for the symmetric tensor `D` as `[D00, D01, D02, D11, D12, D22]`.
fn tensor_times(d: &[f64; 6], g: [f64; 3]) -> [f64; 3] {
    let [d00, d01, d02, d11, d12, d22] = *d;
    [
        d00 * g[0] + d01 * g[1] + d02 * g[2],
        d01 * g[0] + d11 * g[1] + d12 * g[2],
        d02 * g[0] + d12 * g[1] + d22 * g[2],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The patches of the vertices of the local cells of a level: the level with the cells around
/// them (with an overlap of one cell on several processes), the records and the points of its
/// cells, and the pressure tags.
struct Patches {
    /// The level, or its distribution with an overlap of one cell.
    dm: Dm,
    dim: usize,
    /// For each cell of `dm`, the local cell of the level it is, if it is one of this process.
    local: Vec<Option<usize>>,
    /// For each cell of `dm`, its record.
    records: Vec<Record>,
    /// For each cell of `dm`, its points.
    topology: Vec<Topology>,
    /// The points of `dm` each pressure tag marks, in the order listed.
    tags: Vec<(String, BTreeSet<Point>)>,
    /// The number of local cells of the level.
    num_local: usize,
    /// The cells of `dm`.
    cells: Range<Point>,
}

/// The moments of a local cell: for each facet of its cone and each vertex of the facet (in the
/// order of its closure), the moment out of the cell.
type Moments = [[f64; 3]; 4];

/// A moment of the patch of a vertex: through an inner facet from the cell `from` (an index of
/// the cells of the patch) into the cell `to`, or out of the domain through a free facet of
/// `from` (`to` none).
struct Unknown {
    /// The global numbers of `from` and `to` (`i64::MAX` for none), then the index of the facet
    /// in the cone of `from`: the order of the unknowns, the same on every process.
    key: (i64, i64, usize),
    from: usize,
    to: Option<usize>,
    target: f64,
}

impl Patches {
    /// The patches of the level `level` (a DM of a level of dimension `dim`, with its labels)
    /// with the records `records` of its local cells and the pressure tags `tags`. Collective.
    fn new(level: &Dm, dim: usize, records: &[Record], tags: &[&str]) -> Result<Patches> {
        let num_local = level.height_stratum(0)?.len();
        let overlap = Overlap::new(level)?;
        // The records of the cells of the overlap, from the processes of the cells.
        let mut migrated = vec![[0.0; RECORD]; overlap.local().len()];
        for k in 0..RECORD {
            let column: Vec<f64> = records.iter().map(|record| record[k]).collect();
            for (record, value) in migrated.iter_mut().zip(overlap.values(&column)?) {
                record[k] = value;
            }
        }
        let (dm, local) = overlap.into_parts();
        // The points of this process alone: an error of one process is that of all before the
        // collectives of the solve.
        let mine = || -> Result<_> {
            let mut marked = Vec::with_capacity(tags.len());
            for &tag in tags {
                let mut points = BTreeSet::new();
                for value in dm.label_values(tag)? {
                    points.extend(dm.stratum_points(tag, value)?);
                }
                marked.push((tag.to_string(), points));
            }
            let cells = dm.height_stratum(0)?;
            let vertices = dm.depth_stratum(0)?;
            let topology = cells
                .clone()
                .map(|cell| Topology::new(&dm, cell, &vertices, dim))
                .collect::<Result<Vec<_>>>()?;
            Ok((marked, cells, topology))
        };
        let (marked, cells, topology) = agree(&dm.comm(), mine())?;
        Ok(Patches {
            dm,
            dim,
            local,
            records: migrated,
            topology,
            tags: marked,
            num_local,
            cells,
        })
    }

    /// The moments of the local cells of the level. Collective.
    ///
    /// Errors (on every process): see [`Fluxes::equilibrate`].
    fn solve(&self) -> Result<Vec<Moments>> {
        let vertices = self.dm.depth_stratum(0)?;
        let mut moments = vec![[[f64::NAN; 3]; 4]; self.num_local];
        let mut done = vec![false; vertices.len()];
        let mut failure = None;
        // The first pressure tag found inside the domain, the same error on every process.
        let mut inside: Option<usize> = None;
        for (oc, local) in self.local.iter().enumerate() {
            if local.is_none() {
                continue;
            }
            for &z in &self.topology[oc].vertices[..=self.dim] {
                let seen = &mut done[(z - vertices.start) as usize];
                if *seen {
                    continue;
                }
                *seen = true;
                match self.solve_patch(z, &mut moments) {
                    Ok(None) => {}
                    Ok(Some(tag)) => inside = Some(inside.map_or(tag, |t| t.min(tag))),
                    Err(e) => {
                        failure.get_or_insert(e);
                    }
                }
            }
        }
        let comm = self.dm.comm();
        // The smallest index of such a tag on any process, as the largest of its complement.
        let count = self.tags.len() as petsc::sys::PetscInt;
        let first =
            count - comm.max_int(inside.map_or(0, |t| count - t as petsc::sys::PetscInt))?;
        if first < count {
            return Err(PdeError::Unsupported(format!(
                "pressure tag '{}' marks a point inside the domain (a facet, a cell or a vertex \
                 not on a facet of the boundary marked by it): the equilibrated fluxes of the \
                 conservative velocity need the pressure tags on facets of the boundary (edges of \
                 the boundary in 2D, faces in 3D)",
                self.tags[first as usize].0
            )));
        }
        // A failure of a patch: that of the first process which has one, on all.
        agree(&comm, failure.map_or(Ok(moments), Err))
    }

    /// The pressure tag of the points `points` (the star of a vertex, or a facet): the last
    /// listed which marks one of them.
    fn tag_of(&self, points: &[Point]) -> Option<usize> {
        self.tags
            .iter()
            .rposition(|(_, marked)| points.iter().any(|p| marked.contains(p)))
    }

    /// The global number of the cell `cell` of `dm`.
    fn number(&self, cell: Point) -> i64 {
        self.records[(cell - self.cells.start) as usize][0] as i64
    }

    /// Solves the patch of the vertex `z` (see the module documentation) and writes the moments
    /// of its local cells into `moments`.
    ///
    /// `Some` with the index of the pressure tag of `z` if its flow cannot leave through a facet
    /// of the boundary of the tag (the tag marks a point inside the domain); then nothing is
    /// written.
    fn solve_patch(&self, z: Point, moments: &mut [Moments]) -> Result<Option<usize>> {
        let dm = &self.dm;
        let dim = self.dim;
        let star = dm.star(z)?;
        let tag = self.tag_of(&star);
        // The cells K_1..K_n, by global number.
        let mut patch: Vec<Point> = star
            .iter()
            .copied()
            .filter(|p| self.cells.contains(p))
            .collect();
        patch.sort_unstable_by_key(|&cell| self.number(cell));
        let n = patch.len();
        let index = |cell: Point| patch.iter().position(|&c| c == cell);
        let topology = |k: usize| &self.topology[(patch[k] - self.cells.start) as usize];
        let record = |k: usize| &self.records[(patch[k] - self.cells.start) as usize];
        // The index of z among the vertices of each cell.
        let at_z: Vec<usize> = (0..n)
            .map(|k| {
                topology(k).vertices[..=dim]
                    .iter()
                    .position(|&v| v == z)
                    .expect("a cell of the star of a vertex has it")
            })
            .collect();

        // The unknowns, and for each cell and facet of its cone at z, its unknown with the sign
        // of the moment out of the cell (none: a facet of the boundary without flow).
        let mut unknowns: Vec<(Unknown, usize, Option<usize>)> = Vec::new();
        let mut free = false;
        for k in 0..n {
            let cell = topology(k);
            for f in (0..=dim).filter(|&f| cell.opposite[f] != at_z[k]) {
                let facet = cell.facets[f];
                let support = dm.support(facet)?;
                match support.as_slice() {
                    &[_] => {
                        if tag.is_some() && self.tag_of(&[facet]) == tag {
                            free = true;
                            unknowns.push((
                                Unknown {
                                    key: (self.number(patch[k]), i64::MAX, f),
                                    from: k,
                                    to: None,
                                    target: record(k)[5 + f],
                                },
                                f,
                                None,
                            ));
                        }
                    }
                    &[a, b] => {
                        let other = if a == patch[k] { b } else { a };
                        let l = index(other).expect("the cells of a facet at z are around z");
                        if l < k {
                            continue;
                        }
                        let g = topology(l)
                            .facets
                            .iter()
                            .position(|&p| p == facet)
                            .expect("a facet is in the cone of its cells");
                        unknowns.push((
                            Unknown {
                                key: (self.number(patch[k]), self.number(other), f),
                                from: k,
                                to: Some(l),
                                target: 0.5 * (record(k)[5 + f] - record(l)[5 + g]),
                            },
                            f,
                            Some(g),
                        ));
                    }
                    other => {
                        return Err(PdeError::Unsupported(format!(
                            "a facet of {} cells for the conservative flux",
                            other.len()
                        )));
                    }
                }
            }
        }
        unknowns.sort_unstable_by_key(|(u, _, _)| u.key);

        // One component through the facets at z.
        let mut parent: Vec<usize> = (0..n).collect();
        fn root(parent: &mut [usize], mut k: usize) -> usize {
            while parent[k] != k {
                parent[k] = parent[parent[k]];
                k = parent[k];
            }
            k
        }
        for (u, _, _) in &unknowns {
            if let Some(to) = u.to {
                let (a, b) = (root(&mut parent, u.from), root(&mut parent, to));
                parent[a.max(b)] = a.min(b);
            }
        }
        if (0..n).any(|k| root(&mut parent, k) != 0) {
            return Err(PdeError::Unsupported(
                "a vertex whose cells are not connected through their faces at it (where the \
                 boundary touches itself), for the conservative flux"
                    .into(),
            ));
        }
        if let Some(t) = tag
            && !free
        {
            return Ok(Some(t));
        }

        // For each cell and facet of its cone, its unknown and the sign of its moment out of the
        // cell.
        let mut incidence = vec![[None; 4]; n];
        for (i, (u, f, g)) in unknowns.iter().enumerate() {
            incidence[u.from][*f] = Some((i, 1.0));
            if let (Some(to), Some(g)) = (u.to, g) {
                incidence[to][*g] = Some((i, -1.0));
            }
        }
        // L = B B^T and r - B t, per cell in the order of its cone.
        let mut laplacian = vec![0.0; n * n];
        let mut rhs = vec![0.0; n];
        for k in 0..n {
            let mut bt = 0.0;
            for &(i, sign) in incidence[k].iter().flatten() {
                let u = &unknowns[i].0;
                bt += sign * u.target;
                laplacian[k * n + k] += 1.0;
                if let Some(to) = u.to {
                    let other = if to == k { u.from } else { to };
                    laplacian[k * n + other] -= 1.0;
                }
            }
            rhs[k] = record(k)[1 + at_z[k]] - bt;
        }
        // Without a free facet, lambda of K_1 is zero: its row and column are dropped.
        let first = usize::from(!free);
        let m = n - first;
        let mut reduced: Vec<f64> = (first..n)
            .flat_map(|i| (first..n).map(move |j| (i, j)))
            .map(|(i, j)| laplacian[i * n + j])
            .collect();
        let mut lambda = vec![0.0; n];
        lambda[first..].copy_from_slice(&rhs[first..]);
        cholesky_solve(&mut reduced, m, &mut lambda[first..]).ok_or_else(|| {
            PdeError::Unsupported(format!(
                "a vertex patch of {n} cells whose graph Laplacian is not positive definite, for \
                 the conservative flux"
            ))
        })?;

        // mu = t + B^T lambda; the moments of the local cells.
        let mu: Vec<f64> = unknowns
            .iter()
            .map(|(u, _, _)| u.target + lambda[u.from] - u.to.map_or(0.0, |to| lambda[to]))
            .collect();
        for k in 0..n {
            let Some(c) = self.local[(patch[k] - self.cells.start) as usize] else {
                continue;
            };
            let cell = topology(k);
            for f in (0..=dim).filter(|&f| cell.opposite[f] != at_z[k]) {
                let j = cell.facet_vertices[f][..dim]
                    .iter()
                    .position(|&v| v == at_z[k])
                    .expect("a facet at z has z");
                moments[c][f][j] = incidence[k][f].map_or(0.0, |(i, sign)| sign * mu[i]);
            }
        }
        Ok(None)
    }
}

/// Solves `a x = b` for the symmetric positive definite `m x m` matrix `a` (row major, factored
/// in place by Cholesky), `b` overwritten by `x`. `None` if a pivot is not positive.
fn cholesky_solve(a: &mut [f64], m: usize, b: &mut [f64]) -> Option<()> {
    for j in 0..m {
        let mut d = a[j * m + j];
        for k in 0..j {
            d -= a[j * m + k] * a[j * m + k];
        }
        if d.is_nan() || d <= 0.0 {
            return None;
        }
        let d = d.sqrt();
        a[j * m + j] = d;
        for i in j + 1..m {
            let mut s = a[i * m + j];
            for k in 0..j {
                s -= a[i * m + k] * a[j * m + k];
            }
            a[i * m + j] = s / d;
        }
    }
    // L y = b, then L^T x = y.
    for i in 0..m {
        let mut s = b[i];
        for k in 0..i {
            s -= a[i * m + k] * b[k];
        }
        b[i] = s / a[i * m + i];
    }
    for i in (0..m).rev() {
        let mut s = b[i];
        for k in i + 1..m {
            s -= a[k * m + i] * b[k];
        }
        b[i] = s / a[i * m + i];
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use petsc::Petsc;

    use super::{PdeError, agree, cholesky_solve};

    /// The error of [`agree`] on 2 processes, the same variant and text on both: none where no
    /// process has one; that of the only process with one, a PETSc error on process 1 and on
    /// process 0; that of process 0 where both have one.
    #[test]
    fn error_agrees_on_2_processes() {
        const NAME: &str = "fluxes::tests::error_agrees_on_2_processes";
        if test_support::ranks() == 1 {
            test_support::parallel(2, &[NAME]);
            return;
        }
        let p = Petsc::init(&[]).unwrap();
        let comm = p.comm();
        let rank = comm.rank();
        const MESSAGE: &str = "a failure of PETSc";
        let petsc = || {
            PdeError::Petsc(petsc::Error {
                code: 63,
                message: MESSAGE.to_string(),
            })
        };
        let is_petsc =
            |e: &PdeError| matches!(e, PdeError::Petsc(e) if e.code == 63 && e.message == MESSAGE);
        assert_eq!(agree(&comm, Ok(rank)).unwrap(), rank);
        for root in [1, 0] {
            let local = if rank == root { Err(petsc()) } else { Ok(()) };
            let e = agree(&comm, local).unwrap_err();
            assert!(is_petsc(&e), "process {rank}, failure on {root}: {e}");
        }
        let local: Result<(), _> = Err(if rank == 0 {
            PdeError::Unsupported("a patch".to_string())
        } else {
            petsc()
        });
        let e = agree(&comm, local).unwrap_err();
        assert!(
            matches!(&e, PdeError::Unsupported(m) if m == "a patch"),
            "process {rank}: {e}"
        );
    }

    /// The Laplacian of a path of three cells with a free facet at the first: solved exactly.
    #[test]
    fn cholesky_solves_a_small_laplacian() {
        let mut a = vec![2.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 1.0];
        let x = [1.0, 2.0, 3.0];
        let mut b: Vec<f64> = (0..3)
            .map(|i| (0..3).map(|j| a[i * 3 + j] * x[j]).sum())
            .collect();
        cholesky_solve(&mut a, 3, &mut b).unwrap();
        for (b, x) in b.iter().zip(x) {
            assert!((b - x).abs() < 1e-14, "{b} against {x}");
        }
        let mut singular = vec![1.0, -1.0, -1.0, 1.0];
        assert!(cholesky_solve(&mut singular, 2, &mut [0.0, 0.0]).is_none());
    }
}
