//! Operators on a [`Discretization`]: transport (mass, advection and diffusion with coefficients
//! at the quadrature points, the reaction lumped), in the Galerkin form or the low-order form of
//! algebraic flux correction, and sources at quadrature points.

use std::cell::{Cell, Ref, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use ceed::{CVector, EvalMode, FieldVector, Operator, QFunction};
use petsc::{AsVec, AsVecMut, InsertMode, Matrix, ShellOperator, VecMut, VecRef, Vector};

use crate::afc::{Edges, Linearization};
use crate::discretization::{Counts, Shared};
use crate::qfunctions::{self as qf, GEOMETRY_2D_SIZE, TRANSPORT_DATA_SIZE};
use crate::{Discretization, PdeError, PointData, Result};

/// The terms of the transport equation `m u_t + r u + vel . grad u - div(D grad u) = f` a
/// [`Transport`] operator applies (`m`, `r`, `D` and the velocity `vel` from its [`PointData`]).
/// The reaction is lumped: `R_L`, the diagonal of `int r v_i`, the row sums of the mass matrix
/// weighted with `r` (no negative off-diagonal entries, whatever the step: a sink keeps every
/// value non-negative), and so is the backflow term on the boundary
/// ([`PointData::with_backflow`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Terms {
    /// The steady terms, `R_L + A + K_D (+ B_L)`: `A` advection (`int (vel . grad u) v`), `K_D`
    /// the stiffness matrix of `D`, `B_L` the lumped backflow term.
    Steady,
    /// The mass term, `M_m`: the mass matrix weighted with `m`.
    Mass,
    /// The Jacobian of an implicit time step, `shift M_m + R_L + A + K_D (+ B_L)`.
    Jacobian,
}

impl Terms {
    /// The value of `TransportContext.terms` in `transport.h`.
    fn context(self) -> f64 {
        match self {
            Terms::Steady => 0.0,
            Terms::Mass => 1.0,
            Terms::Jacobian => 2.0,
        }
    }
}

/// The transport operator on global vectors of a [`Discretization`], with the coefficients of a
/// [`PointData`] at its quadrature points: of the weak form of
/// `shift m u + r u + vel . grad u - div(D grad u)`, the terms [`Terms`] selects. With a velocity
/// the operator is not symmetric. `shift` is the shift of an implicit time step (in 1/s), which
/// [`Terms::Jacobian`] applies.
///
/// Two forms ([`Transport::new`], [`Transport::low_order`]):
/// - Galerkin: the mass, advection and diffusion of libCEED (`transport.h`), the lumped
///   reaction and backflow term added as a diagonal;
/// - low order, of algebraic flux correction ([`crate::afc`]): the Galerkin form plus the graph
///   Laplacian of the edges of the mesh with the artificial diffusion `d_ij` (steady terms) and
///   the off-diagonal entries `m_ij` of the mass matrix (mass term: the lumped mass), an
///   M-matrix at every shift.
///
/// The coefficients are fixed; the shift may be changed between applications. As a
/// [`ShellOperator`] it is a Jacobian: essential dofs are zero in its input (and absent from its
/// output); the residual of nonzero essential values comes from [`Transport::apply_local`].
/// Each operator has its own libCEED operator and work vectors, and shares the restrictions,
/// basis and geometry of the discretization, and its point data with other operators of it.
#[derive(Debug)]
pub struct Transport {
    pub shift: f64,
    terms: Terms,
    data: Rc<PointData>,
    shared: Rc<Shared>,
    qf: RefCell<QFunction>,
    op: Operator,
    /// The context the QFunction holds: `[shift, terms]`.
    context: Cell<[f64; 2]>,
    /// The values of the coordinate entries of libCEED of the steady terms and of the mass
    /// term, once assembled, of which the values of the Jacobian at a shift `s` are
    /// `steady + s mass` (the Jacobian is affine in the shift).
    affine: RefCell<Option<Affine>>,
    /// This process's share of the lumped terms, by entry of local vectors: the reaction and the
    /// backflow term of the steady terms (zero for the mass term), and the sink of
    /// [`Transport::set_sink`]: `reaction` plus the sink.
    lumped: Vec<f64>,
    /// The reaction and the backflow term alone.
    reaction: Vec<f64>,
    /// The edges of the low-order form, which this process owns; none for the Galerkin form.
    edges: Option<Arc<Edges>>,
    /// Local vectors: the input of [`ShellOperator::mult`], and results.
    work: RefCell<Work>,
}

/// The values of the coordinate entries of libCEED of an operator, by term.
#[derive(Debug)]
struct Affine {
    steady: Vec<f64>,
    mass: Vec<f64>,
}

#[derive(Debug)]
struct Work {
    x: Vector,
    y: Vector,
}

impl Transport {
    /// The operator of the terms `terms` with the coefficients `data` on `disc`, in the Galerkin
    /// form, with shift 0. Collective.
    ///
    /// Errors: [`PdeError::Unsupported`] unless `data` has a value per quadrature point of
    /// `disc`.
    pub fn new(disc: &Discretization, data: Rc<PointData>, terms: Terms) -> Result<Transport> {
        let n = disc.num_quadrature_points();
        if data.len() != n {
            return Err(PdeError::Unsupported(format!(
                "point data of {} points on a discretization of {n} quadrature points",
                data.len()
            )));
        }
        let shared = disc.shared();
        let ceed = &shared.ceed;
        let dim = shared.basis.dim();
        // SAFETY: the fields and the context (two values, `TransportContext`) match what
        // Transport2D reads and writes.
        let mut qf = unsafe {
            QFunction::interior(
                ceed,
                1,
                Some(qf::slidesim_pde_Transport2D),
                qf::TRANSPORT_2D,
            )
        }?;
        qf.add_input("u", 1, EvalMode::Interp)?;
        qf.add_input("du", dim, EvalMode::Grad)?;
        qf.add_input("q_data", GEOMETRY_2D_SIZE, EvalMode::None)?;
        qf.add_input("p_data", TRANSPORT_DATA_SIZE, EvalMode::None)?;
        qf.add_output("v", 1, EvalMode::Interp)?;
        qf.add_output("dv", dim, EvalMode::Grad)?;
        let shift = 0.0;
        let context = [shift, terms.context()];
        qf.set_context(&context)?;
        let mut op = Operator::new(ceed, &qf)?;
        let (r, b) = (Some(&shared.restriction), Some(&shared.basis));
        op.set_field("u", r, b, FieldVector::Active)?;
        op.set_field("du", r, b, FieldVector::Active)?;
        op.set_field(
            "q_data",
            Some(&shared.q_data_restriction),
            None,
            FieldVector::Passive(&shared.q_data),
        )?;
        data.with_packed(ceed, disc.points_per_cell(), |p_data| {
            // libCEED keeps a reference to the vector.
            op.set_field(
                "p_data",
                Some(&shared.p_data_restriction),
                None,
                FieldVector::Passive(p_data),
            )?;
            Ok(())
        })?;
        op.set_field("v", r, b, FieldVector::Active)?;
        op.set_field("dv", r, b, FieldVector::Active)?;
        let lumped = match terms {
            Terms::Mass => vec![0.0; shared.local_size],
            Terms::Steady | Terms::Jacobian
                if data.reaction().iter().all(|&r| r == 0.0) && data.backflow().is_empty() =>
            {
                vec![0.0; shared.local_size]
            }
            Terms::Steady | Terms::Jacobian => {
                let mut reaction = SourceField::new(disc)?;
                reaction.values_mut().copy_from_slice(data.reaction());
                let mut lumped = vec![0.0; shared.local_size];
                reaction.apply_local(&mut lumped)?;
                for &(i, value) in data.backflow() {
                    lumped[i] += value;
                }
                lumped
            }
        };
        if terms == Terms::Jacobian {
            Counts::count(&shared.counts.jacobians);
        }
        Ok(Transport {
            shift,
            terms,
            data,
            shared: Rc::clone(shared),
            qf: RefCell::new(qf),
            op,
            context: Cell::new(context),
            affine: RefCell::new(None),
            reaction: lumped.clone(),
            lumped,
            edges: None,
            work: RefCell::new(Work {
                x: disc.local_vector()?,
                y: disc.local_vector()?,
            }),
        })
    }

    /// The operator of [`Transport::new`] in the low-order form of algebraic flux correction (see
    /// [`Transport`]), with the edges of `disc` and the coefficients of the Galerkin form between
    /// their nodes, summed over the cells of every process. Collective.
    ///
    /// Errors: as [`Transport::new`].
    pub fn low_order(
        disc: &Discretization,
        data: Rc<PointData>,
        terms: Terms,
    ) -> Result<Transport> {
        let mut op = Transport::new(disc, data, terms)?;
        let (rows, cols) = op.op.assemble_coo_symbolic()?;
        let affine = op.affine()?;
        let edges = Edges::new(disc, &rows, &cols, &affine.steady, &affine.mass)?;
        drop(affine);
        op.edges = Some(Arc::new(edges));
        Ok(op)
    }

    /// The operator of [`Transport::low_order`] with the edges `edges` of an operator on the same
    /// level of the mesh, with or without essential boundaries (the same local vectors), and the
    /// same velocity, diffusion and mass. Collective.
    pub(crate) fn low_order_with(
        disc: &Discretization,
        data: Rc<PointData>,
        terms: Terms,
        edges: Arc<Edges>,
    ) -> Result<Transport> {
        let mut op = Transport::new(disc, data, terms)?;
        op.edges = Some(edges);
        Ok(op)
    }

    /// Sets a lumped sink besides the reaction of the steady terms: `sink`, this process's share
    /// of its diagonal by entry of local vectors (the row sums of `int s v_i v_j` of a sink rate
    /// `s` weighted with the porosity, as the reaction), or none, replacing the sink set before.
    /// Applied, assembled and in the diagonal from then on (not by the matrices assembled
    /// before).
    ///
    /// Errors: [`PdeError::Unsupported`] for the mass term, or for a sink not of one value per
    /// entry of local vectors.
    pub(crate) fn set_sink(&mut self, sink: Option<&[f64]>) -> Result<()> {
        let n = self.reaction.len();
        if self.terms == Terms::Mass || sink.is_some_and(|s| s.len() != n) {
            return Err(PdeError::Unsupported(format!(
                "a sink of {:?} values on the terms {:?} with {n} entries of local vectors",
                sink.map(<[f64]>::len),
                self.terms,
            )));
        }
        match sink {
            Some(sink) => {
                for ((l, r), s) in self.lumped.iter_mut().zip(&self.reaction).zip(sink) {
                    *l = r + s;
                }
            }
            None => self.lumped.copy_from_slice(&self.reaction),
        }
        Ok(())
    }

    /// The terms the operator applies.
    pub fn terms(&self) -> Terms {
        self.terms
    }

    /// The coefficients at the quadrature points.
    pub fn data(&self) -> &Rc<PointData> {
        &self.data
    }

    /// The edges of the low-order form; none for the Galerkin form.
    pub(crate) fn edges(&self) -> Option<&Arc<Edges>> {
        self.edges.as_ref()
    }

    /// The coefficient of the graph Laplacian of the low-order form on each edge, `weight(d_ij,
    /// m_ij)` with the shift of the operator: `d_ij` for the steady terms, `m_ij` for the mass
    /// term, `d_ij + shift m_ij` for the Jacobian. Empty for the Galerkin form.
    fn edge_weights(&self) -> Vec<f64> {
        let Some(edges) = &self.edges else {
            return Vec::new();
        };
        edges
            .iter()
            .map(|e| match self.terms {
                Terms::Steady => e.diffusion,
                Terms::Mass => e.mass,
                Terms::Jacobian => e.diffusion + self.shift * e.mass,
            })
            .collect()
    }

    /// Passes the current shift to the QFunction, if it changed.
    fn update_context(&self) -> Result<()> {
        let context = [self.shift, self.terms.context()];
        if self.context.get() != context {
            self.qf.borrow_mut().set_context(&context)?;
            self.context.set(context);
        }
        Ok(())
    }

    /// `y = A x_local` into the global vector `y`, for the local vector `x_local` with its
    /// essential values (for example set by [`Discretization::set_essential_values`]): the
    /// operator applied to the function `x_local`, tested against the functions of the global
    /// dofs. Collective.
    pub fn apply_local(&self, x_local: &Vector, y: &mut impl AsVecMut) -> Result<()> {
        let mut work = self.work.borrow_mut();
        self.apply_into(x_local, &mut work.y, y)
    }

    /// `y = A x_local` through the local vector `y_local`.
    fn apply_into(
        &self,
        x_local: &Vector,
        y_local: &mut Vector,
        y: &mut impl AsVecMut,
    ) -> Result<()> {
        self.update_context()?;
        let weights = self.edge_weights();
        // libCEED views the arrays of the local vectors in place.
        let applied = x_local.with_array(|x| {
            y_local.with_array_mut(|y| {
                self.op.apply_slices(x, y)?;
                for ((y, x), r) in y.iter_mut().zip(x).zip(&self.lumped) {
                    *y += r * x;
                }
                if let Some(edges) = &self.edges {
                    for (e, w) in edges.iter().zip(&weights) {
                        let [i, j] = e.ends;
                        let flux = w * (x[i] - x[j]);
                        y[i] += flux;
                        y[j] -= flux;
                    }
                }
                Ok::<_, ceed::Error>(())
            })
        });
        applied???;
        y.zero()?;
        self.shared
            .dm
            .local_to_global(y_local, InsertMode::Add, y)?;
        Ok(())
    }

    /// `y = A x` for the global vectors `x` and `y`, with zero essential values. Collective.
    pub(crate) fn mult_global(&self, x: &impl AsVec, y: &mut impl AsVecMut) -> Result<()> {
        let mut work = self.work.borrow_mut();
        let Work {
            x: x_local,
            y: y_local,
        } = &mut *work;
        // Essential dofs are not in `x`: they stay zero.
        x_local.zero()?;
        self.shared.dm.global_to_local(x, x_local)?;
        self.apply_into(x_local, y_local, y)
    }

    fn diagonal_global(&self, d: &mut impl AsVecMut) -> Result<()> {
        self.update_context()?;
        let mut diagonal = CVector::new(&self.shared.ceed, self.shared.local_size)?;
        self.op.assemble_diagonal(&mut diagonal)?;
        let weights = self.edge_weights();
        let mut work = self.work.borrow_mut();
        diagonal.with_array(|values| {
            work.y.with_array_mut(|y| {
                y.copy_from_slice(values);
                for (y, r) in y.iter_mut().zip(&self.lumped) {
                    *y += r;
                }
                if let Some(edges) = &self.edges {
                    for (e, w) in edges.iter().zip(&weights) {
                        let [i, j] = e.ends;
                        y[i] += w;
                        y[j] += w;
                    }
                }
            })
        })??;
        d.zero()?;
        self.shared
            .dm
            .local_to_global(&work.y, InsertMode::Add, d)?;
        Ok(())
    }

    /// The operator as an AIJ matrix on global vectors, assembled by libCEED in coordinate
    /// format (for coarse levels and direct solvers). Rows and columns of essential dofs are left
    /// out, like the dofs themselves; entries of rows owned by another process are sent to it.
    /// Collective.
    pub fn assemble(&self) -> Result<Matrix> {
        let mut matrix = self.pattern()?;
        self.reassemble(&mut matrix)?;
        Ok(matrix)
    }

    /// The steady terms and the mass term of a Jacobian ([`Terms::Jacobian`]) assembled as two
    /// AIJ matrices of the pattern of [`Transport::assemble`] (the mass term zero at the
    /// entries of the lumped terms): `[steady, mass]`, of which the Jacobian at a shift `s` is
    /// `steady + s mass`. From the values the assembly of the Jacobian keeps (see
    /// [`Transport::reassemble`]), computed once for both. Collective.
    ///
    /// Errors: [`PdeError::Unsupported`] for the other terms.
    pub fn assemble_terms(&self) -> Result<[Matrix; 2]> {
        if self.terms != Terms::Jacobian {
            return Err(PdeError::Unsupported(format!(
                "the steady and mass terms of an operator of the terms {:?}: of a Jacobian only",
                self.terms
            )));
        }
        let mut steady = self.pattern()?;
        let mut mass = steady.duplicate()?;
        self.reassemble_steady(&mut steady)?;
        let affine = self.affine()?;
        let edges: Vec<_> = self.edges.iter().flat_map(|edges| edges.iter()).collect();
        let laplacian = |w: f64| [w, -w, -w, w];
        let values = coo_values(
            &affine.mass,
            &vec![0.0; self.lumped.len()],
            edges.iter().map(|e| laplacian(e.mass)),
        );
        mass.set_values_coo(&values)?;
        Ok([steady, mass])
    }

    /// Assembles the steady terms of a Jacobian ([`Terms::Jacobian`]) again into `steady`, a
    /// matrix of [`Transport::assemble_terms`]: after a change of the sink
    /// ([`Transport::set_sink`]). Collective.
    ///
    /// Errors: [`PdeError::Unsupported`] for the other terms.
    pub(crate) fn reassemble_steady(&self, steady: &mut Matrix) -> Result<()> {
        if self.terms != Terms::Jacobian {
            return Err(PdeError::Unsupported(format!(
                "the steady terms of an operator of the terms {:?}: of a Jacobian only",
                self.terms
            )));
        }
        let affine = self.affine()?;
        let edges = self.edges.iter().flat_map(|edges| edges.iter());
        let values = coo_values(
            &affine.steady,
            &self.lumped,
            edges.map(|e| [e.diffusion, -e.diffusion, -e.diffusion, e.diffusion]),
        );
        steady.set_values_coo(&values)?;
        Ok(())
    }

    /// An AIJ matrix of the coordinate pattern of the operator, its values unset: the entries
    /// of libCEED, then the diagonal entries of the lumped terms (one per entry of local
    /// vectors), then four per edge of the low-order form (`ii`, `ij`, `ji`, `jj`). Collective.
    fn pattern(&self) -> Result<Matrix> {
        let (mut rows, mut cols) = self.op.assemble_coo_symbolic()?;
        for i in 0..self.shared.local_size as i64 {
            rows.push(i);
            cols.push(i);
        }
        for e in self.edges.iter().flat_map(|edges| edges.iter()) {
            let [i, j] = e.ends.map(|n| n as i64);
            rows.extend([i, i, j, j]);
            cols.extend([i, j, i, j]);
        }
        let shared = &self.shared;
        let global = |local: Vec<i64>| -> Result<Vec<i64>> {
            local
                .into_iter()
                .map(|i| {
                    usize::try_from(i)
                        .ok()
                        .and_then(|i| shared.local_to_global.get(i).copied())
                        .ok_or_else(|| {
                            PdeError::Unsupported(format!(
                                "assembled entry at local index {i} of a local vector of length \
                                 {}",
                                shared.local_size
                            ))
                        })
                })
                .collect()
        };
        let (rows, cols) = (global(rows)?, global(cols)?);
        let (local_rows, global_rows) = shared.global_sizes;
        let comm = shared.dm.comm();
        Ok(Matrix::aij_coo(
            &comm,
            local_rows,
            global_rows,
            &rows,
            &cols,
        )?)
    }

    /// Assembles the operator with its current shift again into `matrix`, from
    /// [`Transport::assemble`] of this operator or of one on the same discretization with the
    /// same terms, form and edges: the coordinate pattern ([`Transport::pattern`]) keeps the
    /// places of the entries, and only their values are computed again, with the shift of the
    /// time of the call. The Jacobian ([`Terms::Jacobian`]) assembles its steady and mass terms
    /// once, at its first assembly, and combines them for each shift (equal to its assembly at
    /// the shift up to rounding): the assembly of libCEED costs several applications of the
    /// operator, the combination one pass over the entries. Collective.
    pub fn reassemble(&self, matrix: &mut Matrix) -> Result<()> {
        if self.terms == Terms::Jacobian {
            Counts::count(&self.shared.counts.jacobian_assemblies);
        }
        let weights = self.edge_weights();
        self.reassemble_weighted(matrix, &weights)
    }

    /// The Jacobian of algebraic flux correction with the linearization `linear` as a new matrix
    /// of the pattern of [`Transport::assemble`] (see [`Transport::reassemble_limited`]).
    /// Collective.
    pub(crate) fn assemble_limited(&self, linear: &[Linearization]) -> Result<Matrix> {
        let mut matrix = self.pattern()?;
        self.reassemble_limited(&mut matrix, linear)?;
        Ok(matrix)
    }

    /// Assembles the Jacobian of algebraic flux correction into `matrix`, from
    /// [`Transport::assemble`] of this low-order operator: the low-order Jacobian less the
    /// derivatives of the limited antidiffusive fluxes of its edges, linearized as `linear`
    /// says ([`crate::afc`]): the Galerkin form where no flux is limited. Collective.
    pub(crate) fn reassemble_limited(
        &self,
        matrix: &mut Matrix,
        linear: &[Linearization],
    ) -> Result<()> {
        let blocks = self.edge_weights().into_iter().zip(linear).map(|(w, l)| {
            // The flux enters the residual of i with -1, of j with +1.
            let [g, h] = match *l {
                Linearization::Fraction(alpha) => [alpha * w, -alpha * w],
                Linearization::Room(gh) => gh,
            };
            [w - g, -w - h, -w + g, w + h]
        });
        self.reassemble_blocks(matrix, blocks)
    }

    /// Assembles the operator with the weights `weights` of the graph Laplacian of its edges
    /// into `matrix`.
    fn reassemble_weighted(&self, matrix: &mut Matrix, weights: &[f64]) -> Result<()> {
        self.reassemble_blocks(matrix, weights.iter().map(|&w| [w, -w, -w, w]))
    }

    /// Assembles the operator with the entries `ii`, `ij`, `ji`, `jj` of each of its edges from
    /// `blocks` into `matrix`.
    fn reassemble_blocks(
        &self,
        matrix: &mut Matrix,
        blocks: impl Iterator<Item = [f64; 4]>,
    ) -> Result<()> {
        let galerkin = match self.terms {
            Terms::Jacobian => {
                let affine = self.affine()?;
                affine
                    .steady
                    .iter()
                    .zip(&affine.mass)
                    .map(|(s, m)| s + self.shift * m)
                    .collect()
            }
            Terms::Steady | Terms::Mass => {
                self.update_context()?;
                self.op.assemble_coo_values()?.with_array(<[f64]>::to_vec)?
            }
        };
        let values = coo_values(&galerkin, &self.lumped, blocks);
        matrix.set_values_coo(&values)?;
        Ok(())
    }

    /// The values of the coordinate entries of libCEED of the steady and the mass terms,
    /// computed at the first call.
    fn affine(&self) -> Result<Ref<'_, Affine>> {
        if self.affine.borrow().is_none() {
            let affine = Affine {
                steady: self.coo_values([0.0, Terms::Steady.context()])?,
                mass: self.coo_values([1.0, Terms::Mass.context()])?,
            };
            *self.affine.borrow_mut() = Some(affine);
        }
        Ok(Ref::map(self.affine.borrow(), |affine| {
            affine.as_ref().expect("computed above")
        }))
    }

    /// The values of the coordinate entries of libCEED of the operator with the context
    /// `context` (`[shift, terms]`) instead of its own, which it sets again at its next use.
    fn coo_values(&self, context: [f64; 2]) -> Result<Vec<f64>> {
        self.qf.borrow_mut().set_context(&context)?;
        self.context.set(context);
        Ok(self.op.assemble_coo_values()?.with_array(<[f64]>::to_vec)?)
    }

    /// The discretization of the operator.
    pub fn discretization(&self) -> Discretization {
        Discretization::from_shared(Rc::clone(&self.shared))
    }
}

/// The values of the coordinate entries of [`Transport::pattern`]: those of libCEED
/// `galerkin`, the lumped terms `lumped`, and the entries `ii`, `ij`, `ji`, `jj` of each edge.
fn coo_values(
    galerkin: &[f64],
    lumped: &[f64],
    blocks: impl Iterator<Item = [f64; 4]>,
) -> Vec<f64> {
    let mut values = Vec::with_capacity(galerkin.len() + lumped.len());
    values.extend_from_slice(galerkin);
    values.extend_from_slice(lumped);
    for block in blocks {
        values.extend(block);
    }
    values
}

impl ShellOperator for Transport {
    fn mult(&self, x: &VecRef<'_>, y: &mut VecMut<'_>) -> petsc::Result<()> {
        self.mult_global(x, y).map_err(PdeError::into_petsc)
    }

    fn diagonal(&self, d: &mut VecMut<'_>) -> petsc::Result<()> {
        self.diagonal_global(d).map_err(PdeError::into_petsc)
    }
}

/// A [`Transport`] shared between a shell matrix (as its [`ShellOperator`]) and the code which
/// changes its shift while PETSc owns the matrix: an implicit time integrator changes the shift
/// each step.
#[derive(Clone, Debug)]
pub struct SharedOperator(pub Rc<RefCell<Transport>>);

impl ShellOperator for SharedOperator {
    fn mult(&self, x: &VecRef<'_>, y: &mut VecMut<'_>) -> petsc::Result<()> {
        self.0.borrow().mult(x, y)
    }

    fn diagonal(&self, d: &mut VecMut<'_>) -> petsc::Result<()> {
        self.0.borrow().diagonal(d)
    }
}

/// The values of a field of a [`Discretization`] at its quadrature points, in their layout.
#[derive(Debug)]
pub(crate) struct PointValues {
    op: Operator,
}

impl PointValues {
    pub(crate) fn new(disc: &Discretization) -> Result<PointValues> {
        let shared = disc.shared();
        let ceed = &shared.ceed;
        // SAFETY: the fields match what Values reads and writes; no context.
        let mut qf =
            unsafe { QFunction::interior(ceed, 1, Some(qf::slidesim_pde_Values), qf::VALUES) }?;
        qf.add_input("u", 1, EvalMode::Interp)?;
        qf.add_output("u_q", 1, EvalMode::None)?;
        let mut op = Operator::new(ceed, &qf)?;
        op.set_field(
            "u",
            Some(&shared.restriction),
            Some(&shared.basis),
            FieldVector::Active,
        )?;
        op.set_field(
            "u_q",
            Some(&shared.point_restriction),
            None,
            FieldVector::Active,
        )?;
        Ok(PointValues { op })
    }

    /// The values of the function `x_local` (a local vector, with its essential values) at the
    /// quadrature points of the local cells, into `values`.
    pub(crate) fn apply(&self, x_local: &Vector, values: &mut [f64]) -> Result<()> {
        x_local.with_array(|x| self.op.apply_slices(x, values))??;
        Ok(())
    }
}

/// A field given at the quadrature points of a [`Discretization`] (a source in mM/s), and its
/// integral against the test functions, `int f v`.
///
/// The values are stored as the discretization lays out values at points: point `q` of local
/// cell `e` at `e * Q + q`, in the order of [`Discretization::quadrature_points`].
#[derive(Debug)]
pub struct SourceField {
    values: Vec<f64>,
    shared: Rc<Shared>,
    op: Operator,
    /// A local vector for results.
    work: RefCell<Vector>,
}

impl SourceField {
    /// The field on `disc`, zero at every point, integrated against the test functions `v`.
    pub fn new(disc: &Discretization) -> Result<SourceField> {
        let shared = disc.shared();
        let ceed = &shared.ceed;
        // SAFETY: the fields match what Mass reads and writes; no context.
        let mut qf =
            unsafe { QFunction::interior(ceed, 1, Some(qf::slidesim_pde_Mass), qf::MASS) }?;
        qf.add_input("q_data", GEOMETRY_2D_SIZE, EvalMode::None)?;
        qf.add_input("f", 1, EvalMode::None)?;
        qf.add_output("v", 1, EvalMode::Interp)?;
        let mut op = Operator::new(ceed, &qf)?;
        op.set_field(
            "q_data",
            Some(&shared.q_data_restriction),
            None,
            FieldVector::Passive(&shared.q_data),
        )?;
        op.set_field(
            "f",
            Some(&shared.point_restriction),
            None,
            FieldVector::Active,
        )?;
        op.set_field(
            "v",
            Some(&shared.restriction),
            Some(&shared.basis),
            FieldVector::Active,
        )?;
        Ok(SourceField {
            values: vec![0.0; disc.num_quadrature_points()],
            shared: Rc::clone(disc.shared()),
            op,
            work: RefCell::new(disc.local_vector()?),
        })
    }

    /// The values at the local quadrature points.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The values at the local quadrature points, for writing.
    pub fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    /// `b = int f v` for the test functions `v` of the global dofs, into the global vector `b`.
    /// Collective.
    pub fn apply(&self, b: &mut impl AsVecMut) -> Result<()> {
        let mut local = self.work.borrow_mut();
        local.with_array_mut(|y| self.apply_local(y))??;
        b.zero()?;
        self.shared
            .dm
            .local_to_global(&*local, InsertMode::Add, b)?;
        Ok(())
    }

    /// The integral over the local cells against the test functions of the entries of local
    /// vectors into `y` (this process's share of `int f v`).
    pub(crate) fn apply_local(&self, y: &mut [f64]) -> Result<()> {
        self.op.apply_slices(&self.values, y)?;
        Ok(())
    }
}
