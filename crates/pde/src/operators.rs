//! Operators on a [`Discretization`]: transport (mass, advection and diffusion with coefficients
//! at the quadrature points, the reaction lumped), in the Galerkin form or the low-order form of
//! algebraic flux correction, and sources at quadrature points.

use std::cell::{Cell, Ref, RefCell, RefMut};
use std::rc::Rc;
use std::sync::Arc;

use ceed::{CVector, EvalMode, FieldVector, Operator, QFunction};
use parallel::Parallel;
use petsc::{AsVec, AsVecMut, InsertMode, Matrix, ShellOperator, VecMut, VecRef, Vector};
use rayon::prelude::*;

use crate::afc::{Edge, Edges, Linearization};
use crate::discretization::{Counts, Shared};
use crate::qfunctions as qf;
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
/// - low order, of algebraic flux correction (`crate::afc`): the Galerkin form plus the graph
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
    /// Reused numeric buffer in the order of the PETSc COO pattern.
    assembly: Rc<RefCell<Vec<f64>>>,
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
        let (dim, kernels) = (shared.dim, shared.kernels);
        // SAFETY: the fields and the context (two values, `TransportContext`) match what
        // Transport<dim>D reads and writes.
        let (transport, source) = kernels.transport;
        let mut qf = unsafe { QFunction::interior(ceed, 1, transport, source) }?;
        qf.add_input("u", 1, EvalMode::Interp)?;
        qf.add_input("du", dim, EvalMode::Grad)?;
        qf.add_input("q_data", kernels.geometry_size, EvalMode::None)?;
        qf.add_input("p_data", kernels.data_size, EvalMode::None)?;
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
        data.with_packed(ceed, disc.points_per_cell(), dim, |p_data| {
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
            assembly: Rc::clone(&shared.assembly),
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

    /// Reuses one numeric COO workspace across levels assembled in sequence.
    pub(crate) fn share_assembly_buffer(&mut self, finest: &Discretization) {
        self.assembly = Rc::clone(&finest.shared().assembly);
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
    /// term, `d_ij + shift m_ij` for the Jacobian.
    fn edge_weights(&self) -> impl Iterator<Item = f64> + '_ {
        self.edges
            .iter()
            .flat_map(|edges| edges.iter())
            .map(|e| edge_weight(self.terms, self.shift, &e))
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
        // libCEED views the arrays of the local vectors in place.
        let applied = x_local.with_array(|x| {
            y_local.with_array_mut(|y| {
                self.op.apply_slices(x, y)?;
                for ((y, x), r) in y.iter_mut().zip(x).zip(&self.lumped) {
                    *y += r * x;
                }
                if let Some(edges) = &self.edges {
                    for e in edges.iter() {
                        let [i, j] = e.ends;
                        let w = edge_weight(self.terms, self.shift, &e);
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
        let mut work = self.work.borrow_mut();
        diagonal.with_array(|values| {
            work.y.with_array_mut(|y| {
                y.copy_from_slice(values);
                for (y, r) in y.iter_mut().zip(&self.lumped) {
                    *y += r;
                }
                if let Some(edges) = &self.edges {
                    for e in edges.iter() {
                        let [i, j] = e.ends;
                        let w = edge_weight(self.terms, self.shift, &e);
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
        let steady = self.assemble_steady()?;
        let mut mass = steady.duplicate()?;
        let affine = self.affine()?;
        let mut values = self.assembly_buffer(affine.mass.len());
        values.extend_from_slice(&affine.mass);
        values.resize(affine.mass.len() + self.lumped.len(), 0.0);
        for e in self.edges.iter().flat_map(|edges| edges.iter()) {
            let w = e.mass;
            values.extend([w, -w, -w, w]);
        }
        mass.set_values_coo(&values)?;
        Ok([steady, mass])
    }

    /// Assembles the steady terms alone, without building a mass matrix.
    pub(crate) fn assemble_steady(&self) -> Result<Matrix> {
        let mut steady = self.pattern()?;
        self.reassemble_steady(&mut steady)?;
        Ok(steady)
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
        let mut values = self.assembly_buffer(affine.steady.len());
        values.extend_from_slice(&affine.steady);
        values.extend_from_slice(&self.lumped);
        for e in edges {
            values.extend([e.diffusion, -e.diffusion, -e.diffusion, e.diffusion]);
        }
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
    /// same terms, form and edges: the coordinate pattern (`Transport::pattern`) keeps the
    /// places of the entries, and only their values are computed again, with the shift of the
    /// time of the call. The Jacobian ([`Terms::Jacobian`]) assembles its steady and mass terms
    /// once, at its first assembly, and combines them for each shift (equal to its assembly at
    /// the shift up to rounding): the assembly of libCEED costs several applications of the
    /// operator, the combination one pass over the entries. Collective.
    pub fn reassemble(&self, matrix: &mut Matrix) -> Result<()> {
        if self.terms == Terms::Jacobian {
            Counts::count(&self.shared.counts.jacobian_assemblies);
        }
        self.reassemble_blocks(matrix, self.edge_weights().map(|w| [w, -w, -w, w]))
    }

    /// The Jacobian of algebraic flux correction with the linearization `linear` as a new matrix
    /// of the pattern of [`Transport::assemble`] (see [`Transport::reassemble_limited`]), its
    /// values on the threads of `parallel`. Collective.
    pub(crate) fn assemble_limited(
        &self,
        linear: &[Linearization],
        parallel: &Parallel,
    ) -> Result<Matrix> {
        let mut matrix = self.pattern()?;
        self.reassemble_limited(&mut matrix, linear, parallel)?;
        Ok(matrix)
    }

    /// Assembles the Jacobian of algebraic flux correction into `matrix`, from
    /// [`Transport::assemble`] of this low-order operator: the low-order Jacobian less the
    /// derivatives of the limited antidiffusive fluxes of its edges, linearized as `linear`
    /// says ([`crate::afc`]): the Galerkin form where no flux is limited. The values on the
    /// threads of `parallel` ([`Transport::limited_values`]), and written into the matrix there,
    /// as `MatSetValuesCOO` writes them ([`Matrix::set_values_coo_on`]). Collective.
    pub(crate) fn reassemble_limited(
        &self,
        matrix: &mut Matrix,
        linear: &[Linearization],
        parallel: &Parallel,
    ) -> Result<()> {
        let mut values = self.assembly.borrow_mut();
        self.limited_values(linear, parallel, &mut values)?;
        matrix.set_values_coo_on(&values, parallel)?;
        Ok(())
    }

    /// The values of the coordinate entries of [`Transport::reassemble_limited`] (of
    /// `Transport::pattern`): the entries of the element matrices of libCEED (for the Jacobian,
    /// `steady + shift mass` of its two assemblies) in blocks of [`ELEMENT_BLOCK`] entries, the
    /// lumped terms, and the four entries of each edge in blocks of [`REASSEMBLY_BLOCK`] edges,
    /// on the threads of `parallel`, into `values` (resized; every entry is written). Each entry
    /// is computed by one thread as the serial assembly computes it from
    /// [`Transport::limited_blocks`]: the values are those of that loop, bit for bit, on any
    /// number of threads.
    pub(crate) fn limited_values(
        &self,
        linear: &[Linearization],
        parallel: &Parallel,
        values: &mut Vec<f64>,
    ) -> Result<()> {
        let edge_count = self.edges.as_deref().map_or(0, Edges::len);
        assert_eq!(linear.len(), edge_count, "a linearization per edge");
        // The entries of the element matrices: of the Jacobian's two assemblies, or of libCEED
        // (read in place, in the array libCEED lends).
        match self.terms {
            Terms::Jacobian => {
                let affine = self.affine()?;
                let elements = Elements::Affine(&affine.steady, &affine.mass);
                self.fill_limited(elements, linear, parallel, values);
            }
            Terms::Steady | Terms::Mass => {
                self.update_context()?;
                self.op.assemble_coo_values()?.with_array(|assembled| {
                    self.fill_limited(Elements::Assembled(assembled), linear, parallel, values);
                })?;
            }
        }
        Ok(())
    }

    /// The values of [`Transport::limited_values`] from the entries `elements_of` of the element
    /// matrices.
    fn fill_limited(
        &self,
        elements_of: Elements<'_>,
        linear: &[Linearization],
        parallel: &Parallel,
        values: &mut Vec<f64>,
    ) {
        let edges = self.edges.as_deref();
        let edge_count = edges.map_or(0, Edges::len);
        let element_entries = match elements_of {
            Elements::Affine(steady, _) => steady.len(),
            Elements::Assembled(assembled) => assembled.len(),
        };
        let lumped = &self.lumped;
        values.resize(element_entries + lumped.len() + 4 * edge_count, 0.0);
        let (elements, rest) = values.split_at_mut(element_entries);
        let (lumped_values, edge_values) = rest.split_at_mut(lumped.len());
        lumped_values.copy_from_slice(lumped);
        let (terms, shift) = (self.terms, self.shift);
        parallel.run(|| {
            let out = elements.par_chunks_mut(ELEMENT_BLOCK);
            match elements_of {
                Elements::Assembled(assembled) => out
                    .zip(assembled.par_chunks(ELEMENT_BLOCK))
                    .for_each(|(out, assembled)| out.copy_from_slice(assembled)),
                Elements::Affine(steady, mass) => out
                    .zip(steady.par_chunks(ELEMENT_BLOCK))
                    .zip(mass.par_chunks(ELEMENT_BLOCK))
                    .for_each(|((out, steady), mass)| {
                        for ((out, s), m) in out.iter_mut().zip(steady).zip(mass) {
                            *out = s + shift * m;
                        }
                    }),
            }
            if let Some(edges) = edges {
                let (by_edge, []) = edge_values.as_chunks_mut::<4>() else {
                    unreachable!("4 entries per edge");
                };
                by_edge
                    .par_chunks_mut(REASSEMBLY_BLOCK)
                    .enumerate()
                    .for_each(|(b, out)| {
                        for (k, out) in out.iter_mut().enumerate() {
                            let e = b * REASSEMBLY_BLOCK + k;
                            let w = edge_weight(terms, shift, &edges.edge(e));
                            *out = limited_block(w, linear[e]);
                        }
                    });
            }
        });
    }

    /// The entries `ii`, `ij`, `ji`, `jj` of each edge of [`Transport::reassemble_limited`] with
    /// the linearization `linear`, one edge after the other: in serial edge order, which
    /// [`Transport::limited_values`] computes on threads.
    #[cfg(test)]
    pub(crate) fn limited_blocks<'a>(
        &'a self,
        linear: &'a [Linearization],
    ) -> impl Iterator<Item = [f64; 4]> + 'a {
        self.edge_weights()
            .zip(linear)
            .map(|(w, &l)| limited_block(w, l))
    }

    /// The values of [`Transport::limited_values`] by the loop over the entries on one thread
    /// ([`Transport::values_of_blocks`]), as before the threads: for the test of their bits.
    #[cfg(test)]
    pub(crate) fn limited_values_serial(&self, linear: &[Linearization]) -> Result<Vec<f64>> {
        Ok(self.values_of_blocks(self.limited_blocks(linear))?.clone())
    }

    /// Assembles the operator with the entries `ii`, `ij`, `ji`, `jj` of each of its edges from
    /// `blocks` into `matrix`.
    fn reassemble_blocks(
        &self,
        matrix: &mut Matrix,
        blocks: impl Iterator<Item = [f64; 4]>,
    ) -> Result<()> {
        let values = self.values_of_blocks(blocks)?;
        matrix.set_values_coo(&values)?;
        Ok(())
    }

    /// The values of the coordinate entries of the operator with the entries `ii`, `ij`, `ji`,
    /// `jj` of each of its edges from `blocks`, one after the other.
    fn values_of_blocks(
        &self,
        blocks: impl Iterator<Item = [f64; 4]>,
    ) -> Result<RefMut<'_, Vec<f64>>> {
        let mut values = match self.terms {
            Terms::Jacobian => {
                let affine = self.affine()?;
                let mut values = self.assembly_buffer(affine.steady.len());
                values.extend(
                    affine
                        .steady
                        .iter()
                        .zip(&affine.mass)
                        .map(|(s, m)| s + self.shift * m),
                );
                values
            }
            Terms::Steady | Terms::Mass => {
                self.update_context()?;
                self.op.assemble_coo_values()?.with_array(|galerkin| {
                    let mut values = self.assembly_buffer(galerkin.len());
                    values.extend_from_slice(galerkin);
                    values
                })?
            }
        };
        values.extend_from_slice(&self.lumped);
        for block in blocks {
            values.extend(block);
        }
        Ok(values)
    }

    fn assembly_buffer(&self, galerkin_len: usize) -> RefMut<'_, Vec<f64>> {
        let edges = self.edges.as_ref().map_or(0, |edges| edges.len());
        let mut values = self.assembly.borrow_mut();
        values.clear();
        values.reserve_exact(galerkin_len + self.lumped.len() + 4 * edges);
        values
    }

    pub(crate) fn with_affine_terms<T>(&self, f: impl FnOnce(&[f64], &[f64]) -> T) -> Result<T> {
        let affine = self.affine()?;
        Ok(f(&affine.steady, &affine.mass))
    }

    pub(crate) fn lumped_entries(&self) -> &[f64] {
        &self.lumped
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

/// The edges of a block of the values of [`Transport::limited_values`] on threads, and the
/// entries of the element matrices of a block ([`ELEMENT_BLOCK`], those of as many cells of P1
/// triangles): a few microseconds of work each, and blocks enough per thread to even them out
/// (35 of edges and 6 of entries on the lobule's 35,000 edges and 5,900 cells, 230 and 40 on
/// the 7 lobules). The values do not depend on them: each is computed by one thread.
const REASSEMBLY_BLOCK: usize = 1024;
const ELEMENT_BLOCK: usize = 9 * REASSEMBLY_BLOCK;

/// The entries of the element matrices of [`Transport::limited_values`]: assembled by libCEED, or
/// `steady + shift mass` from the steady and the mass terms.
#[derive(Clone, Copy)]
enum Elements<'a> {
    Assembled(&'a [f64]),
    Affine(&'a [f64], &'a [f64]),
}

/// The weight of the graph Laplacian of the edge `e` in the low-order operator of the terms
/// `terms` at the shift `shift`: `d_ij`, `m_ij`, or `d_ij + shift m_ij`.
fn edge_weight(terms: Terms, shift: f64, e: &Edge) -> f64 {
    match terms {
        Terms::Steady => e.diffusion,
        Terms::Mass => e.mass,
        Terms::Jacobian => e.diffusion + shift * e.mass,
    }
}

/// The entries `ii`, `ij`, `ji`, `jj` of an edge of the weight `w` in the Jacobian of algebraic
/// flux correction with the linearization `linear` of its limited flux.
fn limited_block(w: f64, linear: Linearization) -> [f64; 4] {
    // The flux enters the residual of i with -1, of j with +1.
    let [g, h] = match linear {
        Linearization::Fraction(alpha) => [alpha * w, -alpha * w],
        Linearization::Room(gh) => gh,
    };
    [w - g, -w - h, -w + g, w + h]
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
            unsafe { QFunction::interior(ceed, 1, Some(qf::voxstrata_pde_Values), qf::VALUES) }?;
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
            unsafe { QFunction::interior(ceed, 1, Some(qf::voxstrata_pde_Mass), qf::MASS) }?;
        qf.add_input("q_data", shared.kernels.geometry_size, EvalMode::None)?;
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

#[cfg(test)]
mod tests {
    use std::path::Path;

    use ceed::{Ceed, DEFAULT_RESOURCE};
    use contracts::{LengthUnit, MeshSource, SCENE_VERSION, Scene, Units};
    use mesh::Mesh;
    use petsc::Petsc;

    use super::*;

    /// A random number in `[0, 1)` from the state `x` (xorshift), the same on every platform.
    fn random(x: &mut u64) -> f64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        (*x >> 11) as f64 / (1u64 << 53) as f64
    }

    /// The values of the Jacobian of algebraic flux correction (and of its steady terms alone,
    /// assembled by libCEED) on `tissue_small` refined 3 times, with advection, at a shift, and
    /// a linearization of the fluxes at random (fractions and rooms), on the threads
    /// ([`Transport::limited_values`]) against the loop over the entries on one thread: equal as
    /// bytes, on 1 and 3 threads.
    #[test]
    fn coo_values_bitwise_unchanged() {
        let Some(runs) = test_support::on_threads(
            1,
            &[1, 3],
            "operators::tests::coo_values_bitwise_unchanged",
            || {
                let p = Petsc::init(&[]).unwrap();
                let parallel = Parallel::new(test_support::threads()).unwrap();
                let scene = Scene {
                    version: SCENE_VERSION.to_string(),
                    dimension: 2,
                    units: Units {
                        length: LengthUnit::Um,
                    },
                    mesh: MeshSource::Gmsh {
                        path: Path::new(env!("CARGO_MANIFEST_DIR"))
                            .join("../../testdata/meshes/tissue_small.msh"),
                    },
                    maps: Vec::new(),
                    slide: None,
                };
                let mesh = Mesh::load(&p, &scene, 3, &mut |_| {}).unwrap();
                let ceed = Ceed::new(DEFAULT_RESOURCE).unwrap();
                let disc = Discretization::hierarchy(&mesh, &ceed, 1, &["vessel_wall"])
                    .unwrap()
                    .pop()
                    .unwrap();
                let n = disc.num_quadrature_points();
                let data = Rc::new(
                    PointData::isotropic(&disc, &vec![1.0; n], &vec![0.1; n], &vec![700.0; n])
                        .with_velocity(vec![[300.0, -200.0, 0.0]; n]),
                );
                let mut state = 0x9e37_79b9_7f4a_7c15;
                let mut bytes = Vec::new();
                for terms in [Terms::Jacobian, Terms::Steady] {
                    let mut op = Transport::low_order(&disc, Rc::clone(&data), terms).unwrap();
                    op.shift = 0.37;
                    let edges = op.edges().unwrap().len();
                    let linear: Vec<Linearization> = (0..edges)
                        .map(|_| {
                            let r = random(&mut state);
                            if r < 0.5 {
                                Linearization::Fraction(2.0 * r)
                            } else {
                                Linearization::Room([random(&mut state), -random(&mut state)])
                            }
                        })
                        .collect();
                    let serial = op.limited_values_serial(&linear).unwrap();
                    // Into a buffer of NaNs of the full length, which every entry overwrites.
                    let mut threaded = vec![f64::NAN; serial.len()];
                    op.limited_values(&linear, &parallel, &mut threaded)
                        .unwrap();
                    // Several blocks of edges and of entries of libCEED.
                    assert!(edges > 2 * REASSEMBLY_BLOCK, "{edges} edges");
                    assert!(threaded.len() - 4 * edges > 2 * ELEMENT_BLOCK);
                    let as_bytes =
                        |v: &[f64]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
                    assert!(as_bytes(&threaded) == as_bytes(&serial), "{terms:?}");
                    bytes.extend(as_bytes(&threaded));
                }
                Some(bytes)
            },
        ) else {
            return;
        };
        assert!(runs[1] == runs[0], "3 threads against 1");
    }
}

#[cfg(test)]
mod device_bench;
