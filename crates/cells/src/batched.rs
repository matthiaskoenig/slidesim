//! The batched path: the cells of a process as one libCEED operator of the QFunction of their
//! model ([`BatchedCells`]).

use std::ffi::c_void;
use std::os::raw::c_int;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use ceed::sys::{CeedInt, CeedScalar};
use ceed::{CVector, Ceed, ElemRestriction, EvalMode, FieldVector, Operator, QFunction};
use contracts::CellsSpec;
use parallel::{Parallel, catch_panic};
use petsc::OwnedComm;
use rayon::prelude::*;
use sbmlsim_abi::{IntegratorSettings, Tolerance};
use sbmlsim_c::{
    CONTROL, CONTROL_DONE, CONTROL_FAILED, CONTROL_T, COUNTS, INPUTS, Library, OUTPUTS,
    RosenbrockContext,
};
use sbmlsim_engine::Stepper;

use crate::balance::Balance;
use crate::model::{Drives, Outputs, QModel, Work, check_driven_advance};
use crate::{
    CellModel, CellSetup, CellSolver, CellStats, CellsError, Checkpoint, H_MIN, MAX_ATTEMPTS,
    OutputValue, Poison, Result, agree, failed_message, no_checkpoint, unfinished_message,
};

/// The QFunction of a library, of the signature of `CeedQFunctionUser`.
type Function = unsafe extern "C" fn(
    *mut c_void,
    CeedInt,
    *const *const CeedScalar,
    *const *mut CeedScalar,
) -> c_int;

// The context of the QFunction is its five values, in the order of `RosenbrockContext`.
const _: () = assert!(size_of::<RosenbrockContext>() == 5 * size_of::<f64>());

/// The points of a block of [`BatchedCells`]: the threads of the process advance the points of
/// an advance in blocks of this many (the last one the rest), each block on the operator of the
/// thread which takes it. A point costs the steps of a cell over an advance, microseconds to
/// milliseconds, so a block is a millisecond or more of work: enough to make the cost of handing
/// it to a thread small, and blocks enough per thread (24 on the lobule of 5902 cells) to even
/// out the stiff cells over the threads. The results do not depend on it (each point is its own
/// cell); a test sets another ([`BatchedCells::set_block`]).
pub const CELL_BLOCK: usize = 256;

/// The cells of a process as one libCEED operator: one point per cell (one element of one node
/// per cell, strided restrictions, no basis), the QFunction of the model
/// ([`sbmlsim_c::generate_qfunction`]: the model with the Rosenbrock integrator RODAS4, step
/// attempts per point until it reaches the end of the advance, at most `MAX_ATTEMPTS`, 10^6)
/// compiled once and loaded by every process ([`CellModel::new`]; `sbmlsim_c`, cached across
/// processes and runs).
///
/// The cells are initialized as the engine path initializes its steppers (a
/// [`sbmlsim_engine::Stepper`] of the model of the C target per cell, the defaults, the cell's
/// parameters, the initial assignments), so both paths start from the same states.
///
/// An advance sets the paths of the linked species (driven species) into the parameters of each
/// cell and its accumulators to 0, then applies
/// the operator once (it reads the fields of one set of vectors and writes the other): each cell
/// steps until it reaches the end of the advance or fails, so a process reads and writes its
/// cells once per advance and a cell which is done waits for no other. (One attempt per
/// application, which the QFunction allows for calls of bounded work, passes over every cell as
/// often as the cell of the most attempts needs, the cells which are done included.) Each cell
/// takes its own steps with the tolerances of the spec and keeps its step from one advance to
/// the next, so a cell depends on no other cell, the number of processes, the backend or its
/// blocks. A cell fails where its next step would be smaller than `H_MIN` = 1e-10 (in the time
/// unit of the model) or too small to advance the time, which rejected steps cause (an error
/// estimate above the tolerances, values which are not finite, a singular Jacobian), or after
/// `MAX_ATTEMPTS` step attempts in one advance.
///
/// With the balance of the work ([`CellsSpec::balance`], `Balance`), the points of the operator
/// are the cells this process keeps and those other processes send it (their states with the
/// blood, parameters and controls), whose states, controls and counts go back after the
/// application.
///
/// A GPU backend advances the rank in one operator on the calling thread. CPU backends
/// advance points in blocks of [`CELL_BLOCK`] on the threads of the process
/// ([`Parallel`]), a thread taking the next block when it is done with one. Each thread has an
/// operator of its own (its `Batch`, on a `Ceed` of its own, of the resource of the `Ceed` of
/// the cells): made at its first block and kept for the run, and made again with room for an
/// eighth more where a block does not fit. The points beyond those of a block are done, so the
/// QFunction copies them. As each point is its own cell, the results are the same, bit for bit,
/// on any number of threads and for any size of the blocks. The error of a block (libCEED's, or
/// a panic, a bug, caught as [`CellsError::Panicked`]) is that of the first block which failed,
/// so it does not depend on the threads either.
pub struct BatchedCells {
    species: Vec<String>,
    state_ids: Vec<String>,
    /// Of every cell, `n_cells * state_ids.len()`, after the last advance.
    states: Vec<f64>,
    /// The states during an advance, as long as `states`.
    next: Vec<f64>,
    /// Of every cell, in the order of the parameters of the description (the field
    /// `parameters` of the QFunction).
    parameters: Vec<f64>,
    /// The number of parameters of a cell.
    n_parameters: usize,
    /// The control of every cell (`t`, `h`, done, failed), after the last advance.
    control: Vec<f64>,
    /// The accepted and rejected steps of every cell in the last advance.
    counts: Vec<f64>,
    /// The drives of the linked species.
    drives: Drives,
    outputs: Outputs,
    time_unit_s: f64,
    rtol: f64,
    atol: f64,
    elements: Vec<u64>,
    centroids: Vec<[f64; 3]>,
    /// The dimension of the mesh ([`CellSetup::dim`]).
    dim: usize,
    comm: OwnedComm,
    /// The error of a failed advance, after which the cells are not advanced again.
    poison: Poison,
    batches: Batches,
    /// The threads of the process.
    parallel: Parallel,
    /// The points of a block ([`CELL_BLOCK`]).
    block: usize,
    /// The blocks (by their order in an advance) which panic, for the tests of the errors of
    /// the blocks ([`BatchedCells::panic_in_blocks`]): none in a run.
    panics: Vec<usize>,
    /// The work of the cells spread over the processes.
    balance: Balance,
    /// The QFunction of the model, for the operators of the threads.
    qmodel: Arc<QModel>,
    /// The libCEED resource of the operators.
    resource: String,
    /// The time the cells reached (s).
    t: f64,
    /// The cells as [`CellSolver::checkpoint`] kept them.
    checkpoint: Option<Checkpoint>,
}

impl std::fmt::Debug for BatchedCells {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchedCells")
            .field("cells", &self.elements.len())
            .field("species", &self.species)
            .field("state_ids", &self.state_ids)
            .field("time_unit_s", &self.time_unit_s)
            .finish_non_exhaustive()
    }
}

/// The owned cells kept on this rank and the interleaved records exchanged with other ranks.
struct BatchCells<'a> {
    kept: usize,
    states: &'a [f64],
    next: &'a mut [f64],
    drives: &'a Drives,
    parameters: &'a [f64],
    control: &'a mut [f64],
    counts: &'a mut [f64],
    guests: &'a [f64],
    results: &'a mut [f64],
}

/// CPU workers own independent operators. A device uses a single operator on the calling thread.
enum Batches {
    Cpu(Vec<Mutex<Option<Batch>>>),
    Device(Box<Option<Batch>>),
}

/// The operator of a thread and its vectors, on a `Ceed` of its own, of room for `capacity`
/// points: the points beyond those of a block are done, so the QFunction copies them.
struct Batch {
    capacity: usize,
    qfunction: QFunction,
    /// Reads the states, controls and counts of the first of each pair of vectors (and the
    /// parameters) and writes those of the second.
    operator: Operator,
    state: [CVector; 2],
    parameters: CVector,
    control: [CVector; 2],
    counts: [CVector; 2],
    /// The library of the function of the QFunction, dropped after the QFunction and the
    /// operators (the fields are dropped in their order).
    _library: Arc<Library>,
}

// SAFETY: a `Batch` owns its `Ceed` and every object made on it, so every clone of the `Rc` of
// that `Ceed` (each wrapper keeps one) is inside the `Batch` and moves with it: none is left on
// the thread it came from. libCEED's objects are plain memory of the process, which its CPU
// backends keep no thread-local state about, so another thread may use them, one at a time:
// `BatchedCells` keeps each `Batch` behind a `Mutex` and only the thread of its index uses it.
// The library of the QFunction is shared (`Arc`), and its function only reads its inputs and
// context and writes its outputs, with no state of its own, so the threads may call it at once.
// The argument covers every field of `Batch` (the `Ceed` objects, the library and `capacity`):
// a new field joins it, which `send_fields` asks for.
unsafe impl Send for Batch {}

/// Fails to compile when `Batch` gains a field: the SAFETY argument of its `Send` is to cover it.
#[allow(dead_code)]
fn send_fields(batch: Batch) {
    let Batch {
        capacity: _,
        qfunction: _,
        operator: _,
        state: _,
        parameters: _,
        control: _,
        counts: _,
        _library: _,
    } = batch;
}

impl Batch {
    /// The operator of the QFunction of `qmodel` for `n` points, with `context`, on a `Ceed` of
    /// its own on the backend `resource`.
    fn new(
        resource: &str,
        qmodel: &QModel,
        n: usize,
        context: &RosenbrockContext,
    ) -> Result<Batch> {
        let ceed = &Ceed::new(resource)?;
        let q = &qmodel.q;
        let (ns, np) = (q.state_ids.len(), q.parameter_ids.len());
        let model_error = |e: sbmlsim_c::CError| CellsError::Model {
            message: e.to_string(),
        };
        // SAFETY: the type is the signature `generate_qfunction` writes for the host symbol; the
        // function is only called through the operators, which `Batch` drops before the
        // library.
        let function: Function =
            unsafe { qmodel.library.symbol(&q.host_symbol()) }.map_err(model_error)?;
        let source = format!("{}:{}", qmodel.source.display(), q.function);
        // SAFETY: the fields added below are the inputs and outputs of the QFunction in their
        // order and sizes ([`sbmlsim_c::INPUTS`], [`sbmlsim_c::OUTPUTS`]), and its context is
        // the five values of `RosenbrockContext`, set before any application.
        let mut qfunction = unsafe { QFunction::interior(ceed, 1, Some(function), &source) }?;
        let inputs = [ns, np, CONTROL, COUNTS];
        let outputs = [ns, CONTROL, COUNTS];
        for (name, size) in INPUTS.iter().zip(inputs) {
            qfunction.add_input(name, size, EvalMode::None)?;
        }
        for (name, size) in OUTPUTS.iter().zip(outputs) {
            qfunction.add_output(name, size, EvalMode::None)?;
        }
        qfunction.set_context(&words(context))?;
        // The values of a field point by point, as the caller has them.
        let restriction =
            |size: usize| ElemRestriction::strided_with(ceed, n, 1, size, n * size, [1, 1, size]);
        let restrictions = [
            restriction(ns)?,
            restriction(np)?,
            restriction(CONTROL)?,
            restriction(COUNTS)?,
        ];
        let pair = |size: usize| -> Result<[CVector; 2]> {
            Ok([CVector::new(ceed, n * size)?, CVector::new(ceed, n * size)?])
        };
        let (state, control, counts) = (pair(ns)?, pair(CONTROL)?, pair(COUNTS)?);
        let parameters = CVector::new(ceed, n * np)?;
        let mut operator = Operator::new(ceed, &qfunction)?;
        let read = [&state[0], &parameters, &control[0], &counts[0]];
        for ((name, r), v) in INPUTS.iter().zip(&restrictions).zip(read) {
            operator.set_field(name, Some(r), None, FieldVector::Passive(v))?;
        }
        let written = [&state[1], &control[1], &counts[1]];
        let r = [&restrictions[0], &restrictions[2], &restrictions[3]];
        for ((name, r), v) in OUTPUTS.iter().zip(r).zip(written) {
            operator.set_field(name, Some(r), None, FieldVector::Passive(v))?;
        }
        Ok(Batch {
            capacity: n,
            qfunction,
            operator,
            state,
            parameters,
            control,
            counts,
            _library: Arc::clone(&qmodel.library),
        })
    }

    /// Transfers each field directly between its operator vector and the owned or exchanged cells.
    fn run(
        &mut self,
        context: &RosenbrockContext,
        cells: &mut BatchCells<'_>,
        ns: usize,
        np: usize,
    ) -> Result<(u64, u64)> {
        let sent = ns + np + CONTROL;
        let back = ns + CONTROL + COUNTS;
        let n = cells.kept + cells.guests.len() / sent;
        debug_assert!(n <= self.capacity);
        let mut unused = [0.0; CONTROL];
        unused[CONTROL_T] = context.t1;
        unused[CONTROL_DONE] = 1.0;
        let fill =
            |v: &mut CVector, owned: &[f64], width: usize, offset: usize, padding: &[f64]| {
                let kept = cells.kept * width;
                if cells.guests.is_empty() {
                    return v.set_from_slice_padded(&owned[..kept], padding);
                }
                v.with_array_mut(|a| {
                    a[..kept].copy_from_slice(&owned[..kept]);
                    if width > 0 {
                        for (dst, record) in a[kept..n * width]
                            .chunks_exact_mut(width)
                            .zip(cells.guests.chunks_exact(sent))
                        {
                            dst.copy_from_slice(&record[offset..offset + width]);
                        }
                    }
                    for dst in a[n * width..].chunks_exact_mut(padding.len()) {
                        dst.copy_from_slice(padding);
                    }
                })
            };
        fill(&mut self.state[0], cells.states, ns, 0, &[0.0])?;
        if !cells.drives.species.is_empty() {
            self.state[0].with_array_mut(|a| {
                for y in a[..n * ns].chunks_exact_mut(ns) {
                    cells.drives.reset(y);
                }
            })?;
        }
        fill(&mut self.parameters, cells.parameters, np, ns, &[0.0])?;
        fill(
            &mut self.control[0],
            cells.control,
            CONTROL,
            ns + np,
            &unused,
        )?;
        self.counts[0].set_value(0.0)?;
        self.qfunction.set_context(&words(context))?;
        self.operator.apply_passive()?;
        let mut store = |a: &[f64], owned: &mut [f64], width: usize, offset: usize| {
            let kept = cells.kept * width;
            owned[..kept].copy_from_slice(&a[..kept]);
            if width > 0 {
                for (src, record) in a[kept..n * width]
                    .chunks_exact(width)
                    .zip(cells.results.chunks_exact_mut(back))
                {
                    record[offset..offset + width].copy_from_slice(src);
                }
            }
        };
        self.state[1].with_array(|a| store(a, cells.next, ns, 0))?;
        self.control[1].with_array(|a| store(a, cells.control, CONTROL, ns))?;
        let steps = self.counts[1].with_array(|a| {
            store(a, cells.counts, COUNTS, ns + CONTROL);
            a[..n * COUNTS]
                .as_chunks::<COUNTS>()
                .0
                .iter()
                .fold((0, 0), |(steps, rejected), c| {
                    (steps + c[0] as u64, rejected + c[1] as u64)
                })
        })?;
        Ok(steps)
    }
}

/// Splits owned field slices and interleaved MPI records at the same cell boundaries.
fn blocks(mut cells: BatchCells<'_>, ns: usize, np: usize, block: usize) -> Vec<BatchCells<'_>> {
    let sent = ns + np + CONTROL;
    let back = ns + CONTROL + COUNTS;
    let mut remaining = cells.kept + cells.guests.len() / sent;
    let mut blocks = Vec::with_capacity(remaining.div_ceil(block));
    while remaining > 0 {
        let n = remaining.min(block);
        let kept = cells.kept.min(n);
        let guests = n - kept;
        // A block crossing the ownership boundary contains both local and incoming cells.
        let (states, rest) = cells.states.split_at(kept * ns);
        cells.states = rest;
        let (parameters, rest) = cells.parameters.split_at(kept * np);
        cells.parameters = rest;
        let (next, rest) = std::mem::take(&mut cells.next).split_at_mut(kept * ns);
        cells.next = rest;
        let (control, rest) = std::mem::take(&mut cells.control).split_at_mut(kept * CONTROL);
        cells.control = rest;
        let (counts, rest) = std::mem::take(&mut cells.counts).split_at_mut(kept * COUNTS);
        cells.counts = rest;
        let (input, rest) = cells.guests.split_at(guests * sent);
        cells.guests = rest;
        let (results, rest) = std::mem::take(&mut cells.results).split_at_mut(guests * back);
        cells.results = rest;
        blocks.push(BatchCells {
            kept,
            states,
            parameters,
            next,
            control,
            counts,
            drives: cells.drives,
            guests: input,
            results,
        });
        remaining -= n;
        cells.kept -= kept;
    }
    blocks
}

/// The context as the values of the QFunction's context.
fn words(context: &RosenbrockContext) -> [f64; 5] {
    [
        context.t1,
        context.rtol,
        context.atol,
        context.h_min,
        context.attempts,
    ]
}

/// Whether every cell of the controls `control` is done or failed.
fn finished(control: &[f64]) -> bool {
    control
        .chunks(CONTROL)
        .all(|c| c[CONTROL_DONE] != 0.0 || c[CONTROL_FAILED] != 0.0)
}

impl BatchedCells {
    /// The cells of `setup` with the model `model_sbml` (an SBML document) as `spec` describes
    /// it, on the backend of `ceed` and the threads `parallel`: [`CellModel::new`] (for the
    /// batched path, whatever `spec.solver` says), then [`BatchedCells::with_model`].
    /// Collective.
    pub fn new(
        setup: &CellSetup,
        spec: &CellsSpec,
        model_sbml: &str,
        ceed: &Ceed,
        parallel: &Parallel,
    ) -> Result<BatchedCells> {
        let spec = CellsSpec {
            solver: contracts::CellSolverKind::Batched,
            ..spec.clone()
        };
        let model = CellModel::new(&setup.comm(), &spec, model_sbml)?;
        BatchedCells::with_model(setup, &spec, &model, ceed, parallel)
    }

    /// The cells of `setup` with the model `model`, compiled and checked for `spec` on the
    /// batched path, on the backend of `ceed` (each thread of `parallel` on a `Ceed` of its own
    /// of that resource) and the threads `parallel`. The operator of the calling thread is made
    /// here, those of the other threads at their first block. Collective.
    ///
    /// Errors: [`CellsError::Invalid`] for a setup whose lists are not one entry per cell and
    /// for a model compiled for the engine path; on every process, [`CellsError::Element`] for
    /// a cell whose model does not initialize, and the errors of libCEED.
    pub fn with_model(
        setup: &CellSetup,
        spec: &CellsSpec,
        model: &CellModel,
        ceed: &Ceed,
        parallel: &Parallel,
    ) -> Result<BatchedCells> {
        let comm = setup.owned_comm();
        agree(&comm.comm(), setup.check())?;
        let Some(qmodel) = &model.qfunction else {
            return Err(CellsError::Invalid(
                "the cell model is compiled for the engine path, not for the batched path"
                    .to_string(),
            ));
        };
        let description = &model.description;
        let settings = IntegratorSettings {
            relative_tolerance: spec.rtol,
            absolute_tolerance: Tolerance::Scalar(spec.atol),
            ..IntegratorSettings::default()
        };
        let n = setup.parameters.len();
        let mut states = Vec::with_capacity(n * qmodel.q.state_ids.len());
        let mut parameters = Vec::with_capacity(n * qmodel.q.parameter_ids.len());
        let initialized = setup
            .parameters
            .iter()
            .enumerate()
            .try_for_each(|(i, changes)| {
                let stepper = Stepper::new(
                    Box::new(model.model.clone()),
                    Arc::clone(description),
                    settings.clone(),
                    changes,
                    None,
                )
                .map_err(|e| CellsError::Element {
                    element: setup.elements[i],
                    centroid: setup.centroids[i],
                    dim: setup.dim,
                    message: format!("the cell model does not initialize: {e}"),
                })?;
                states.extend_from_slice(stepper.state());
                parameters.extend_from_slice(stepper.parameters());
                Ok(())
            });
        agree(&comm.comm(), initialized)?;
        let context = RosenbrockContext {
            t1: 0.0,
            rtol: spec.rtol,
            atol: spec.atol,
            h_min: H_MIN,
            attempts: f64::from(MAX_ATTEMPTS),
        };
        let made = ceed
            .resource()
            .map_err(CellsError::from)
            .and_then(|resource| {
                let device = resource.starts_with("/gpu/");
                let block = if device { usize::MAX } else { CELL_BLOCK };
                let make = || {
                    if n == 0 {
                        Ok(None)
                    } else {
                        Batch::new(&resource, qmodel, n.min(block), &context).map(Some)
                    }
                };
                let batches = if device {
                    Batches::Device(Box::new(catch_panic(make)??))
                } else {
                    let workers: Vec<_> =
                        (0..parallel.threads()).map(|_| Mutex::new(None)).collect();
                    parallel.run(|| {
                        catch_panic(|| {
                            *lock(&workers[thread_index()?]) = make()?;
                            Ok::<_, CellsError>(())
                        })?
                    })?;
                    Batches::Cpu(workers)
                };
                Ok((resource, batches, block))
            });
        let (resource, batches, block) = agree(&comm.comm(), made)?;
        Ok(BatchedCells {
            balance: Balance::new(comm.clone(), n, spec.balance),
            qmodel: Arc::clone(qmodel),
            resource,
            batches,
            parallel: parallel.clone(),
            block,
            panics: Vec::new(),
            n_parameters: qmodel.q.parameter_ids.len(),
            species: spec.species.iter().map(|l| l.species.clone()).collect(),
            state_ids: qmodel.q.state_ids.clone(),
            next: vec![0.0; states.len()],
            states,
            parameters,
            // At t = 0, a step to estimate, neither done nor failed.
            control: vec![0.0; n * CONTROL],
            counts: vec![0.0; n * COUNTS],
            drives: model.drives.clone(),
            outputs: Outputs::new(model, spec),
            time_unit_s: spec.time_unit_s,
            rtol: spec.rtol,
            atol: spec.atol,
            elements: setup.elements.clone(),
            centroids: setup.centroids.clone(),
            dim: setup.dim,
            comm,
            poison: Poison::default(),
            t: 0.0,
            checkpoint: None,
        })
    }

    /// Advances the points in blocks of `block` from now on, in place of [`CELL_BLOCK`]: for the
    /// tests of the blocks, whose size the results do not depend on.
    #[doc(hidden)]
    pub fn set_block(&mut self, block: usize) {
        assert!(block > 0, "a block of no points");
        self.block = block;
    }

    /// Makes the blocks `blocks` (by their order in an advance) of the next advances of this
    /// process panic, with the message `a test panic in block <k>`: for the tests of the errors
    /// of the blocks, which take the error of the first block in order, on every process.
    #[doc(hidden)]
    pub fn panic_in_blocks(&mut self, blocks: &[usize]) {
        self.panics = blocks.to_vec();
    }

    /// Bytes reserved for rank-local cell data, balance records, and any checkpoint, plus
    /// the logical size of operator vectors. Backend workspaces, transient MPI messages,
    /// and model metadata are excluded.
    pub fn memory_bytes(&self) -> usize {
        let (ns, np) = (self.state_ids.len(), self.n_parameters);
        let host = self.states.capacity()
            + self.next.capacity()
            + self.parameters.capacity()
            + self.control.capacity()
            + self.counts.capacity();
        let checkpoint = self.checkpoint.as_ref().map_or(0, |c| {
            (c.states.capacity()
                + c.parameters.capacity()
                + c.control.capacity()
                + c.counts.capacity())
                * size_of::<f64>()
                + c.weights.capacity() * size_of::<u64>()
        });
        let capacity: usize = match &self.batches {
            Batches::Cpu(workers) => workers
                .iter()
                .map(|b| lock(b).as_ref().map_or(0, |b| b.capacity))
                .sum(),
            Batches::Device(batch) => batch.as_ref().as_ref().map_or(0, |b| b.capacity),
        };
        let operators = capacity * (2 * (ns + CONTROL + COUNTS) + np);
        (host + operators) * size_of::<f64>()
            + checkpoint
            + self.balance.memory_bytes()
            + self.elements.capacity() * size_of::<u64>()
            + self.centroids.capacity() * size_of::<[f64; 3]>()
    }

    /// The advance of every cell of this process; a failure an error of the first element
    /// which failed. With the balance on, the cells this process keeps and those of other
    /// processes it is sent are advanced here, and the others of this process elsewhere
    /// ([`Balance`]). Collective, if the balance is on.
    fn advance_local(
        &mut self,
        t0: f64,
        t1: f64,
        path: &[[f64; 2]],
        exchange: &mut [f64],
    ) -> Result<CellStats> {
        let n = self.elements.len();
        let (ns, nb, np) = (
            self.state_ids.len(),
            self.drives.species.len(),
            self.n_parameters,
        );
        let valid = check_driven_advance(n, nb, t0, t1, path, exchange);
        // Where a process cannot advance, none does: the error of the one which cannot.
        if !self.balance.plan(valid.is_ok())? {
            return valid.map(|()| CellStats::default());
        }
        let mut stats = CellStats::default();
        let (m0, m1) = (t0 / self.time_unit_s, t1 / self.time_unit_s);
        // Every cell which has not failed starts at t0, with the step it ended the last
        // advance with.
        for control in self.control.chunks_mut(CONTROL) {
            if control[CONTROL_FAILED] == 0.0 {
                control[CONTROL_T] = m0;
                control[CONTROL_DONE] = 0.0;
            }
        }
        let mut values = Vec::new();
        for i in 0..n {
            let p = &mut self.parameters[i * np..(i + 1) * np];
            let cell = &path[i * nb..(i + 1) * nb];
            self.drives
                .write(p, cell, m0, self.time_unit_s, &mut values);
        }
        // The points: the cells kept, then those of other processes.
        let (states, parameters, control) = (&self.states, &self.parameters, &self.control);
        let sent = ns + np + CONTROL;
        let guests = self.balance.scatter(sent, |i, out| {
            out.extend_from_slice(&states[i * ns..(i + 1) * ns]);
            out.extend_from_slice(&parameters[i * np..(i + 1) * np]);
            out.extend_from_slice(&control[i * CONTROL..(i + 1) * CONTROL]);
        })?;
        let kept = self.balance.kept();
        let m = kept + self.balance.guests();
        let context = RosenbrockContext {
            t1: m1,
            rtol: self.rtol,
            atol: self.atol,
            h_min: H_MIN,
            attempts: f64::from(MAX_ATTEMPTS),
        };
        let start = Instant::now();
        // An error here is reported after the results went back, so that no process waits.
        let back = ns + CONTROL + COUNTS;
        let mut results = vec![0.0; (m - kept) * back];
        let capacity = capacity(m, self.block);
        let (qmodel, resource) = (&*self.qmodel, &*self.resource);
        let panics = &self.panics;
        let mut blocks = blocks(
            BatchCells {
                kept,
                states: &self.states,
                next: &mut self.next,
                drives: &self.drives,
                parameters: &self.parameters,
                control: &mut self.control,
                counts: &mut self.counts,
                guests: &guests,
                results: &mut results,
            },
            ns,
            np,
            self.block,
        );
        let run = |batch: &mut Option<Batch>, k: usize, block: &mut BatchCells<'_>| {
            assert!(!panics.contains(&k), "a test panic in block {k}");
            let n = block.kept + block.guests.len() / sent;
            if batch.as_ref().is_none_or(|b| b.capacity < n) {
                *batch = None;
                *batch = Some(Batch::new(resource, qmodel, capacity, &context)?);
            }
            batch
                .as_mut()
                .expect("an operator")
                .run(&context, block, ns, np)
        };
        let ran: Vec<Result<(u64, u64)>> = match &mut self.batches {
            Batches::Cpu(workers) => self.parallel.run(|| {
                blocks
                    .par_iter_mut()
                    .with_max_len(1)
                    .enumerate()
                    .map(|(k, block)| {
                        catch_panic(|| run(&mut lock(&workers[thread_index()?]), k, block))?
                    })
                    .collect()
            }),
            Batches::Device(batch) => blocks
                .iter_mut()
                .enumerate()
                .map(|(k, block)| catch_panic(|| run(batch, k, block))?)
                .collect(),
        };
        let ran = ran
            .into_iter()
            .try_fold((0, 0), |(steps, rejected), result| {
                result.map(|(s, r)| (steps + s, rejected + r))
            });
        stats.seconds = start.elapsed().as_secs_f64();
        let (next, control, counts) = (&mut self.next, &mut self.control, &mut self.counts);
        self.balance.gather(back, &results, |i, record| {
            next[i * ns..(i + 1) * ns].copy_from_slice(&record[..ns]);
            control[i * CONTROL..(i + 1) * CONTROL].copy_from_slice(&record[ns..ns + CONTROL]);
            counts[i * COUNTS..(i + 1) * COUNTS].copy_from_slice(&record[ns + CONTROL..]);
        })?;
        // A process whose operator failed sent back cells it did not advance, which their own
        // processes would report as not reaching t1: the failure of the operator is the error
        // of every process (advance_local is collective here: the gather was).
        (stats.steps, stats.rejected) = agree(&self.comm.comm(), ran)?;
        for (w, c) in self
            .balance
            .weights_mut()
            .iter_mut()
            .zip(self.counts.chunks(COUNTS))
        {
            *w = (c[0] + c[1]) as u64;
        }
        let element = |i: usize, message: String| CellsError::Element {
            element: self.elements[i],
            centroid: self.centroids[i],
            dim: self.dim,
            message,
        };
        let reached = |i: usize| self.control[i * CONTROL + CONTROL_T] * self.time_unit_s;
        if !finished(&self.control) {
            let i = (0..n)
                .find(|&i| {
                    let c = &self.control[i * CONTROL..(i + 1) * CONTROL];
                    c[CONTROL_DONE] == 0.0 && c[CONTROL_FAILED] == 0.0
                })
                .expect("a cell which is not finished");
            return Err(element(i, unfinished_message(t0, t1, reached(i))));
        }
        if let Some(i) = (0..n).find(|&i| self.control[i * CONTROL + CONTROL_FAILED] != 0.0) {
            return Err(element(i, failed_message(t0, t1, reached(i))));
        }
        std::mem::swap(&mut self.states, &mut self.next);
        for i in 0..n {
            let y = &self.states[i * ns..(i + 1) * ns];
            self.drives.read(y, &mut exchange[i * nb..(i + 1) * nb]);
        }
        self.t = t1;
        Ok(stats)
    }

    /// An advance of every cell ([`BatchedCells::advance_local`]), its error on every process
    /// and kept. Collective.
    fn advance_all(
        &mut self,
        t0: f64,
        t1: f64,
        path: &[[f64; 2]],
        exchange: &mut [f64],
    ) -> Result<CellStats> {
        self.poison.check()?;
        let local = self.advance_local(t0, t1, path, exchange);
        let agreed = agree(&self.comm.comm(), local);
        self.poison.keep(agreed)
    }
}

/// The room of the operators for `m` points in blocks of `block`: an eighth more than `m`, so
/// that a few more points in later advances fit, but no more than a block.
fn capacity(m: usize, block: usize) -> usize {
    (m.saturating_add(m / 8)).clamp(1, block)
}

/// The index of this thread in the pool it runs in.
fn thread_index() -> Result<usize> {
    rayon::current_thread_index()
        .ok_or_else(|| CellsError::Invalid("the cells run outside their threads".to_string()))
}

/// The operator in `batch`, whose lock a panic of a thread which held it does not keep: that
/// operator, of an unfinished application, is dropped.
fn lock(batch: &Mutex<Option<Batch>>) -> MutexGuard<'_, Option<Batch>> {
    batch.lock().unwrap_or_else(|poisoned| {
        batch.clear_poison();
        let mut guard = poisoned.into_inner();
        *guard = None;
        guard
    })
}

impl CellSolver for BatchedCells {
    fn n_cells(&self) -> usize {
        self.elements.len()
    }

    fn species(&self) -> &[String] {
        &self.species
    }

    fn state_ids(&self) -> &[String] {
        &self.state_ids
    }

    fn advance_driven(
        &mut self,
        t0: f64,
        t1: f64,
        path: &[[f64; 2]],
        exchange: &mut [f64],
    ) -> Result<CellStats> {
        self.advance_all(t0, t1, path, exchange)
    }

    fn checkpoint(&mut self) -> Result<()> {
        self.poison.check()?;
        let checkpoint = self.checkpoint.get_or_insert_with(Checkpoint::default);
        checkpoint.states.clone_from(&self.states);
        // The drive paths are the only parameters updated during an advance.
        let width = self.drives.indices().count();
        checkpoint.parameters.clear();
        checkpoint.parameters.reserve(self.elements.len() * width);
        for p in self.parameters.chunks_exact(self.n_parameters.max(1)) {
            checkpoint
                .parameters
                .extend(self.drives.indices().map(|k| p[k]));
        }
        checkpoint.control.clone_from(&self.control);
        checkpoint.counts.clone_from(&self.counts);
        checkpoint.weights.clear();
        checkpoint
            .weights
            .extend_from_slice(self.balance.weights_mut());
        checkpoint.t = self.t;
        Ok(())
    }

    fn restore(&mut self) -> Result<()> {
        self.poison.check()?;
        let checkpoint = self.checkpoint.as_ref().ok_or_else(no_checkpoint)?;
        self.states.copy_from_slice(&checkpoint.states);
        let mut values = checkpoint.parameters.iter();
        for p in self.parameters.chunks_exact_mut(self.n_parameters.max(1)) {
            for k in self.drives.indices() {
                p[k] = *values.next().expect("a saved drive parameter");
            }
        }
        self.control.copy_from_slice(&checkpoint.control);
        self.counts.copy_from_slice(&checkpoint.counts);
        self.balance
            .weights_mut()
            .copy_from_slice(&checkpoint.weights);
        self.t = checkpoint.t;
        Ok(())
    }

    fn states(&self) -> &[f64] {
        &self.states
    }

    fn output_values(&self) -> &[OutputValue] {
        self.outputs.values()
    }

    fn outputs(&self, out: &mut Vec<f64>) {
        out.clear();
        let n = self.elements.len();
        let (ns, np) = (self.state_ids.len(), self.n_parameters);
        let t = self.t / self.time_unit_s;
        let mut work = Work::default();
        for i in 0..n {
            self.outputs.push(
                t,
                &self.states[i * ns..(i + 1) * ns],
                &self.parameters[i * np..(i + 1) * np],
                &mut work,
                out,
            );
        }
    }
}
