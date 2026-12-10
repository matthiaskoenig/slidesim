//! The perfusion solve on the CPU: the preconditioned conjugate gradient in double over the
//! tissue's voxels and the trees' nodes, on the threads of the rayon pool it runs in.
//!
//! Every reduction adds blocks of entries one after the other and the blocks' sums in their
//! order ([`sum_blocks`]), every other operation is per entry: the solve is the same bit for bit
//! on any number of threads.

use std::sync::Arc;

use rayon::prelude::*;

use super::balance::{self, BeadFaces, root_flows};
use super::tree::TreeSolver;
use super::{BLOCK, PerfusionSolution, Tissue, Tolerances, sum_blocks};
use crate::multigrid::Multigrid;
use crate::wells::BallSum;
use crate::{PerfusionProblem, VoxelError};

/// The most iterations of the conjugate gradient.
pub(crate) const MAX_ITERATIONS: u32 = 2000;

/// The sum of the well conductances of each voxel of `problem`, the wells of a voxel added in
/// their order ([`crate::Wells::for_each_covering`]), one layer of voxels at a time on the threads
/// of the rayon pool; empty where the problem has no wells.
pub(crate) fn well_diagonal(problem: &PerfusionProblem) -> Vec<f64> {
    if problem.wells.is_empty() {
        return Vec::new();
    }
    let [nx, ny, _] = problem.grid.dims;
    let layer = nx * ny;
    let tissue = &problem.fractions;
    let mut g_sum = vec![0.0; problem.grid.len()];
    g_sum
        .par_chunks_mut(layer)
        .enumerate()
        .for_each(|(k, out)| {
            for (n, sum) in out.iter_mut().enumerate() {
                let v = n + layer * k;
                problem
                    .wells
                    .for_each_covering(v, tissue.tissue(v), |_, g| *sum += g);
            }
        });
    g_sum
}

/// The flow into each well's node from the voxels at `x_t`, `sum g x_t` over the well's links in
/// the shape of every ball sum ([`crate::wells::ball_sum`]), into `sums` (a value per well), the
/// wells on the threads of the rayon pool.
pub(crate) fn well_sums(problem: &PerfusionProblem, x_t: &[f64], sums: &mut [f64]) {
    let tissue = &problem.fractions;
    (sums.par_iter_mut().enumerate()).for_each_init(BallSum::default, |scratch, (w, sum)| {
        *sum = (problem.wells).sum_links(w, tissue, scratch, |v, g| g * x_t[v]);
    });
}

/// Rows of couplings in compressed form: row `i` holds `entries[offsets[i]..offsets[i + 1]]`,
/// each the index of the other unknown and the conductance to it.
#[derive(Debug, Clone)]
pub(crate) struct Rows {
    /// The start of each row and the end of the last.
    offsets: Vec<usize>,
    /// The couplings, row after row.
    entries: Vec<(u32, f64)>,
}

impl Rows {
    /// The rows of `n` unknowns from the couplings `(row, other, g)`, each row's in the order
    /// given.
    pub(crate) fn new(n: usize, couplings: impl Iterator<Item = (u32, u32, f64)> + Clone) -> Rows {
        let mut offsets = vec![0usize; n + 1];
        for (row, _, _) in couplings.clone() {
            offsets[row as usize + 1] += 1;
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let mut fill = offsets.clone();
        let mut entries = vec![(0u32, 0.0f64); offsets[n]];
        for (row, other, g) in couplings {
            entries[fill[row as usize]] = (other, g);
            fill[row as usize] += 1;
        }
        Rows { offsets, entries }
    }

    /// The couplings of row `i`.
    pub(crate) fn row(&self, i: usize) -> &[(u32, f64)] {
        &self.entries[self.offsets[i]..self.offsets[i + 1]]
    }
}

/// The pressure system of a perfusion problem.
struct System<'a> {
    /// The problem.
    problem: &'a PerfusionProblem,
    /// The tissue block's diagonal and the beads' right-hand side.
    tissue: Tissue,
    /// The nodes' block.
    nodes: Nodes,
}

/// The nodes' block of the pressure system, the wells' couplings to the voxels aside.
pub(crate) struct Nodes {
    /// The edges of each node: the other node and the edge's conductance.
    edges: Rows,
    /// The diagonal of each node: its edges, roots and wells.
    diag: Vec<f64>,
    /// The roots' flow into each node with the nodes at 0: conductance times root pressure.
    pub(crate) rhs: Vec<f64>,
}

impl Nodes {
    /// The nodes' block of `problem`.
    pub(crate) fn new(problem: &PerfusionProblem) -> Nodes {
        let graph = &problem.graph;
        let edges = (graph.edges.iter())
            .flat_map(|e| [(e.a, e.b, e.conductance), (e.b, e.a, e.conductance)]);
        let edges = Rows::new(graph.nodes.len(), edges);
        let mut diag: Vec<f64> = (0..graph.nodes.len())
            .map(|v| edges.row(v).iter().map(|&(_, g)| g).sum())
            .collect();
        let mut rhs = vec![0.0; graph.nodes.len()];
        for (root, &pa) in graph.roots.iter().zip(&problem.root_pa) {
            diag[root.node as usize] += root.conductance;
            rhs[root.node as usize] += root.conductance * pa;
        }
        for well in problem.wells.wells() {
            diag[well.node as usize] += well.total;
        }
        Nodes { edges, diag, rhs }
    }

    /// `sum_v (|A_nn| |x| + |b|)_v` over the nodes, the wells' couplings aside
    /// ([`well_magnitude`]): the magnitudes the nodes' residuals are computed from, in blocks
    /// ([`sum_blocks`]).
    pub(crate) fn magnitude(&self, x: &[f64], b: &[f64]) -> f64 {
        sum_blocks(x.len(), |range| {
            range
                .map(|v| {
                    let off: f64 = (self.edges.row(v).iter())
                        .map(|&(u, g)| g * x[u as usize].abs())
                        .sum();
                    self.diag[v] * x[v].abs() + off + b[v].abs()
                })
                .sum()
        })
    }

    /// `y = A_nn x` for the nodes' block `A_nn`, the nodes on the threads of the rayon pool.
    pub(crate) fn apply(&self, x: &[f64], y: &mut [f64]) {
        y.par_chunks_mut(BLOCK).enumerate().for_each(|(b, y)| {
            for (m, y) in y.iter_mut().enumerate() {
                let v = b * BLOCK + m;
                let off: f64 = (self.edges.row(v).iter())
                    .map(|&(u, g)| g * x[u as usize])
                    .sum();
                *y = self.diag[v] * x[v] - off;
            }
        });
    }
}

/// A vector of the system: a value per voxel (0 where the voxel is no unknown) and per node.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Pair {
    /// The voxels' values.
    pub(crate) t: Vec<f64>,
    /// The nodes' values.
    pub(crate) n: Vec<f64>,
}

impl Pair {
    /// The zero vector of `voxels` and `nodes` values.
    fn zero(voxels: usize, nodes: usize) -> Pair {
        Pair {
            t: vec![0.0; voxels],
            n: vec![0.0; nodes],
        }
    }

    /// The dot product with `other`, the voxels' blocks first, then the nodes'.
    fn dot(&self, other: &Pair) -> f64 {
        dot(&self.t, &other.t) + dot(&self.n, &other.n)
    }

    /// `self += alpha other`.
    fn add_scaled(&mut self, alpha: f64, other: &Pair) {
        for (a, b) in [(&mut self.t, &other.t), (&mut self.n, &other.n)] {
            (a.par_chunks_mut(BLOCK), b.par_chunks(BLOCK))
                .into_par_iter()
                .for_each(|(a, b)| a.iter_mut().zip(b).for_each(|(a, b)| *a += alpha * b));
        }
    }

    /// `self = other + beta self`.
    fn scale_and_add(&mut self, beta: f64, other: &Pair) {
        for (a, b) in [(&mut self.t, &other.t), (&mut self.n, &other.n)] {
            (a.par_chunks_mut(BLOCK), b.par_chunks(BLOCK))
                .into_par_iter()
                .for_each(|(a, b)| a.iter_mut().zip(b).for_each(|(a, b)| *a = b + beta * *a));
        }
    }
}

/// The magnitudes of the wells' couplings in the residual: `sum g (|x_n| + |x_t|)` over every
/// link of every well, its conductance `g` once in the voxel's row (times the node's value) and
/// once in the node's (times the voxel's): each well's ([`well_magnitudes`]), then the wells' in
/// their order from 0.
pub(crate) fn well_magnitude(problem: &PerfusionProblem, x_n: &[f64], x_t: &[f64]) -> f64 {
    let mut sum = 0.0;
    for s in well_magnitudes(problem, x_n, x_t) {
        sum += s;
    }
    sum
}

/// The magnitude of each well's couplings, `sum g (|x_n| + |x_t|)` over its links in the shape
/// of every ball sum ([`crate::wells::ball_sum`]), the wells on the threads of the rayon pool.
pub(crate) fn well_magnitudes(problem: &PerfusionProblem, x_n: &[f64], x_t: &[f64]) -> Vec<f64> {
    let tissue = &problem.fractions;
    let wells = problem.wells.wells();
    (0..wells.len())
        .into_par_iter()
        .map_init(BallSum::default, |scratch, w| {
            let node = x_n[wells[w].node as usize].abs();
            (problem.wells).sum_links(w, tissue, scratch, |v, g| g * (node + x_t[v].abs()))
        })
        .collect()
}

/// The dot product of `a` and `b` in blocks ([`sum_blocks`]), on the threads of the rayon pool.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    sum_blocks(a.len(), |range| {
        a[range.clone()]
            .iter()
            .zip(&b[range])
            .map(|(x, y)| x * y)
            .sum()
    })
}

impl<'a> System<'a> {
    /// The system of `problem`.
    fn new(problem: &'a PerfusionProblem) -> System<'a> {
        let tissue = Tissue::new(problem, well_diagonal(problem));
        System {
            problem,
            tissue,
            nodes: Nodes::new(problem),
        }
    }

    /// The right-hand side: the beads' flows into the voxels, the roots' into the nodes.
    fn rhs(&self) -> Pair {
        Pair {
            t: self.tissue.rhs.clone(),
            n: self.nodes.rhs.clone(),
        }
    }

    /// Adds to each voxel's `out` the flow into it from the nodes at `x_n` through its wells,
    /// `-A_tn x_n`, the wells of a voxel in their order; nothing without wells.
    fn add_wells_into_voxels(&self, x_n: &[f64], out: &mut [f64]) {
        let problem = self.problem;
        if problem.wells.is_empty() {
            return;
        }
        let tissue = &problem.fractions;
        let wells = problem.wells.wells();
        out.par_chunks_mut(BLOCK).enumerate().for_each(|(b, out)| {
            for (n, out) in out.iter_mut().enumerate() {
                let v = b * BLOCK + n;
                (problem.wells).for_each_covering(v, tissue.tissue(v), |w, g| {
                    *out += g * x_n[wells[w].node as usize];
                });
            }
        });
    }

    /// `S = sum_i (|A| |x| + |b|)_i` over the unknowns: the magnitudes the residual `b - A x` is
    /// computed from, whose rounding bounds the imbalance ([`super::Tolerances`]). The voxels'
    /// rows in blocks ([`sum_blocks`]), then the nodes' and the wells' couplings.
    fn magnitude(&self, x: &Pair, b: &Pair) -> f64 {
        let grid = &self.problem.grid;
        let face_g = &self.problem.face_g;
        let diag = &self.tissue.diag;
        let stride = [1, grid.dims[0], grid.dims[0] * grid.dims[1]];
        let tissue = sum_blocks(grid.len(), |range| {
            let mut sum = 0.0;
            for at in range {
                let d = diag[at];
                if d > 0.0 {
                    let ijk = grid.ijk(at);
                    sum += d * x.t[at].abs() + b.t[at].abs();
                    for axis in 0..3 {
                        if ijk[axis] > 0 {
                            let below = at - stride[axis];
                            sum += face_g[axis][below] * x.t[below].abs();
                        }
                        if ijk[axis] + 1 < grid.dims[axis] {
                            sum += face_g[axis][at] * x.t[at + stride[axis]].abs();
                        }
                    }
                }
            }
            sum
        });
        tissue + self.nodes.magnitude(&x.n, &b.n) + well_magnitude(self.problem, &x.n, &x.t)
    }

    /// The balance of the flows at `x` (the bead faces `faces`) and the magnitudes `S` there
    /// ([`System::magnitude`], the right-hand side `b`): what the imbalance check reads.
    fn check(&self, faces: &BeadFaces, x: &Pair, b: &Pair) -> (balance::Balance, f64) {
        let source = self.tissue.source;
        let balance = balance::balance(self.problem, faces, source, &x.n, &faces.gather(&x.t));
        (balance, self.magnitude(x, b))
    }

    /// `A x` into `y`, with `sums` a work array of a value per well: a voxel that is no unknown
    /// is an identity row.
    fn apply(&self, x: &Pair, y: &mut Pair, sums: &mut [f64]) {
        let grid = &self.problem.grid;
        let [nx, ny, nz] = grid.dims;
        let layer = nx * ny;
        let stride = [1, nx, layer];
        let face_g = &self.problem.face_g;
        let diag = &self.tissue.diag;
        let (wells, tissue) = (&self.problem.wells, &self.problem.fractions);
        y.t.par_chunks_mut(layer).enumerate().for_each(|(k, y)| {
            for j in 0..ny {
                for i in 0..nx {
                    let at = i + nx * j + layer * k;
                    let d = diag[at];
                    // A voxel that is no unknown, of no positive diagonal (`!(d > 0)`): an
                    // identity row.
                    let unknown = d > 0.0;
                    if !unknown {
                        y[i + nx * j] = x.t[at];
                        continue;
                    }
                    let ijk = [i, j, k];
                    let n = [nx, ny, nz];
                    let mut off = 0.0;
                    for axis in 0..3 {
                        if ijk[axis] > 0 {
                            let below = at - stride[axis];
                            off += face_g[axis][below] * x.t[below];
                        }
                        if ijk[axis] + 1 < n[axis] {
                            off += face_g[axis][at] * x.t[at + stride[axis]];
                        }
                    }
                    // The wells' flows into the voxel, `-A_tn x_n`.
                    let mut from_wells = 0.0;
                    wells.for_each_covering(at, tissue.tissue(at), |w, g| {
                        from_wells += g * x.n[wells.wells()[w].node as usize];
                    });
                    y[i + nx * j] = d * x.t[at] - off - from_wells;
                }
            }
        });
        self.nodes.apply(&x.n, &mut y.n);
        // The wells' flows into the nodes, `-A_nt x_t`, in the wells' order.
        well_sums(self.problem, &x.t, sums);
        for (well, sum) in self.problem.wells.wells().iter().zip(&*sums) {
            y.n[well.node as usize] -= sum;
        }
    }
}

/// The preconditioner: the symmetric block Gauss-Seidel sweep of a tree solve, a V-cycle of the
/// tissue and a tree solve. Its work arrays are kept across its applications.
struct Preconditioner {
    /// The trees' exact solve.
    tree: TreeSolver,
    /// The tissue's multigrid.
    multigrid: Multigrid,
    /// The right-hand side of the V-cycle, a value per voxel; empty without wells, where it is
    /// the residual itself.
    rhs_t: Vec<f64>,
    /// The right-hand side and the solution of a tree solve, a value per node.
    rhs_n: Vec<f64>,
    /// The first tree solve's node values.
    first_n: Vec<f64>,
    /// A value per well.
    sums: Vec<f64>,
}

impl Preconditioner {
    /// `z = M^-1 r` for the system `system`.
    fn apply(&mut self, system: &System, r: &Pair, z: &mut Pair) {
        let has_nodes = !r.n.is_empty();
        let has_wells = !system.problem.wells.is_empty();
        if has_nodes {
            self.rhs_n.copy_from_slice(&r.n);
            self.tree.solve_in_place(&mut self.rhs_n, &mut self.first_n);
        }
        if has_wells {
            self.rhs_t.copy_from_slice(&r.t);
            system.add_wells_into_voxels(&self.first_n, &mut self.rhs_t);
        }
        z.t.par_chunks_mut(BLOCK).for_each(|z| z.fill(0.0));
        let rhs_t = if has_wells { &self.rhs_t } else { &r.t };
        self.multigrid.vcycle(rhs_t, &mut z.t);
        if has_nodes {
            self.rhs_n.copy_from_slice(&r.n);
            well_sums(system.problem, &z.t, &mut self.sums);
            for (well, sum) in system.problem.wells.wells().iter().zip(&self.sums) {
                self.rhs_n[well.node as usize] += sum;
            }
            self.tree.solve_in_place(&mut self.rhs_n, &mut z.n);
        }
    }
}

/// The iterate of the solve whose solution is `solution` of `problem`: the pressures of its
/// unknowns, 0 at the voxels that are none (the bead voxels and those of no pressure).
pub(crate) fn iterate_of(problem: &PerfusionProblem, solution: &PerfusionSolution) -> Pair {
    let bead = |i: usize| problem.bead_tag.get(i).copied().unwrap_or(0) != 0;
    let t = (solution.tissue_pa.iter().enumerate())
        .map(|(i, &p)| if bead(i) || p.is_nan() { 0.0 } else { p })
        .collect();
    Pair {
        t,
        n: solution.node_pa.clone(),
    }
}

/// The imbalance of the flows and the magnitudes `S` of the residual's terms at `x`, as the
/// solve checks them ([`System::check`]).
pub(crate) fn check_at(problem: &PerfusionProblem, x: &Pair) -> (f64, f64) {
    let faces = BeadFaces::new(problem);
    let system = System::new(problem);
    let (balance, magnitude) = system.check(&faces, x, &system.rhs());
    (balance.imbalance, magnitude)
}

/// The iterations the solve goes on past the residual's convergence without lowering the
/// imbalance below [`STAGNATION_FACTOR`] times its lowest before it fails: the imbalance has
/// stopped falling, on its rounding floor, or creeps too slowly to be worth the iterations.
///
/// Each iteration from the first whose residual is within its tolerance computes the true
/// residual and the imbalance, and the recurrence goes on (replaced at the end of a window alone,
/// [`STAGNATION_WINDOW`]). The residual's tolerance does not bound the imbalance: in the trees
/// mode the roots' rows dominate `|b|`, and the imbalance can still be orders of magnitude above
/// its tolerance there, falling by a factor of about 2.5 per iteration (set 10000 at 200 um:
/// 1.1e-7 at the residual's convergence, iteration 13, its tolerance 1.4e-9 met at iteration 23,
/// a floor of 1e-12 from iteration 30 on). The solve therefore goes on while the imbalance falls
/// and stops where in this many iterations no imbalance has fallen below [`STAGNATION_FACTOR`]
/// times the lowest before it; [`MAX_ITERATIONS`] bounds it too.
pub(crate) const IMBALANCE_ITERATIONS: u32 = 10;

/// An iterate whose residual is within its tolerance and whose imbalance is not.
#[derive(Debug, Clone, Copy)]
struct Iterate {
    /// The iteration.
    iteration: u32,
    /// The relative residual.
    residual: f64,
    /// The imbalance.
    imbalance: f64,
    /// The imbalance's tolerance.
    tolerance: f64,
}

/// The convergence of the imbalance after the residual's: the first iteration whose residual
/// was within its tolerance, the iterate of the lowest imbalance since, and the last iteration
/// whose imbalance fell below [`STAGNATION_FACTOR`] times the lowest before it.
#[derive(Debug, Default)]
pub(crate) struct Convergence {
    /// The first iteration whose true residual was within its tolerance.
    first: Option<u32>,
    /// The iterate of the lowest imbalance among those whose residual was within its tolerance.
    best: Option<Iterate>,
    /// The last iteration whose imbalance fell below [`STAGNATION_FACTOR`] times the lowest
    /// before it (the first checked, where none was before): the window of
    /// [`IMBALANCE_ITERATIONS`] starts there.
    fell: u32,
}

impl Convergence {
    /// Whether the residual has been within its tolerance: every iteration from then on
    /// checks the true residual and the imbalance.
    pub(crate) fn residual_converged(&self) -> bool {
        self.first.is_some()
    }

    /// The iteration `iteration` of the true relative residual `residual` and, where it is
    /// within its tolerance, the imbalance and its tolerance `balance`: `Ok(true)` where both
    /// hold (the solve stops), `Ok(false)` to go on.
    ///
    /// An imbalance below the lowest one before it becomes the best iterate; one below
    /// [`STAGNATION_FACTOR`] times that lowest also starts the window of
    /// [`IMBALANCE_ITERATIONS`] anew. A slow creep (a factor of 0.95 per iteration) or noise on
    /// the rounding floor therefore ends the solve, where a strictly lower value alone would run
    /// it to [`MAX_ITERATIONS`].
    ///
    /// Errors: [`VoxelError::Imbalance`] for the [`IMBALANCE_ITERATIONS`]-th iteration after the
    /// last that lowered the imbalance by the factor, without the imbalance's convergence, named
    /// `solver`, with the residual, the imbalance and its tolerance of the best iterate (never of
    /// the last).
    pub(crate) fn step(
        &mut self,
        solver: &'static str,
        iteration: u32,
        residual: f64,
        balance: Option<(f64, f64)>,
    ) -> Result<bool, VoxelError> {
        if let Some((imbalance, tolerance)) = balance {
            if imbalance <= tolerance {
                return Ok(true);
            }
            self.first.get_or_insert(iteration);
            let lowest = self.best.map(|best| best.imbalance);
            if lowest.is_none_or(|lowest| imbalance < STAGNATION_FACTOR * lowest) {
                self.fell = iteration;
            }
            if lowest.is_none_or(|lowest| imbalance < lowest) {
                self.best = Some(Iterate {
                    iteration,
                    residual,
                    imbalance,
                    tolerance,
                });
            }
        }
        if let (Some(first), Some(best)) = (self.first, self.best)
            && iteration >= self.fell + IMBALANCE_ITERATIONS
        {
            return Err(VoxelError::Imbalance {
                solver,
                first,
                fell: self.fell,
                factor: STAGNATION_FACTOR,
                more: IMBALANCE_ITERATIONS,
                best: best.iteration,
                residual: best.residual,
                imbalance: best.imbalance,
                tolerance: best.tolerance,
            });
        }
        Ok(false)
    }
}

/// The iterations over which the true residual must fall by [`STAGNATION_FACTOR`]: it is
/// recomputed every so many iterations, and the solve stops where it has not fallen so.
pub(crate) const STAGNATION_WINDOW: u32 = 50;

/// The factor by which the true residual must fall over [`STAGNATION_WINDOW`] iterations, and
/// the imbalance below its lowest within [`IMBALANCE_ITERATIONS`] past the residual's
/// convergence ([`Convergence`]).
pub(crate) const STAGNATION_FACTOR: f64 = 0.9;

/// The steady perfusion of `problem` on the threads of the rayon pool it runs in, converged at
/// the residual and imbalance of `tolerances` ([`super::solve_with`]).
///
/// The true residual `b - A x` is computed where the recurrence's falls to the residual's
/// tolerance and every [`STAGNATION_WINDOW`] iterations, and replaces the recurrence's; the
/// imbalance and its tolerance ([`super::Tolerances`]) only where the true residual is within
/// its tolerance. From the first such iteration on both are checked every iteration while the
/// imbalance falls, until [`IMBALANCE_ITERATIONS`] iterations have not lowered it
/// ([`Convergence`]), the true residual replacing the recurrence's only at the end of a window,
/// which keeps the conjugate directions; the solve stops at the first iterate within both
/// tolerances. The solve stops with
/// [`VoxelError::Solver`] where the true residual has not fallen by [`STAGNATION_FACTOR`] over
/// the last window, where the conjugate gradient breaks down, and after [`MAX_ITERATIONS`].
pub(crate) fn solve(
    problem: &PerfusionProblem,
    tolerances: &Tolerances,
) -> Result<PerfusionSolution, VoxelError> {
    let rtol = tolerances.residual;
    let faces = BeadFaces::new(problem);
    let mut system = System::new(problem);
    let tree = TreeSolver::new(&problem.graph, &held(problem), &problem.root_pa)?;
    let multigrid = Multigrid::of_operator(&system.tissue.operator(problem));
    // Only the multigrid restricts the parts of the diagonal.
    system.tissue.held = Vec::new();
    system.tissue.well = Vec::new();
    let (voxels, nodes) = (problem.grid.len(), problem.graph.nodes.len());
    let wells = problem.wells.len();
    let mut preconditioner = Preconditioner {
        tree,
        multigrid,
        rhs_t: vec![0.0; if problem.wells.is_empty() { 0 } else { voxels }],
        rhs_n: vec![0.0; nodes],
        first_n: vec![0.0; nodes],
        sums: vec![0.0; wells],
    };
    let mut sums = vec![0.0; wells];

    let b = system.rhs();
    let b_norm = b.dot(&b).sqrt();
    let system = system;
    // The imbalance of `x` and its tolerance.
    let check = |x: &Pair| {
        let (balance, magnitude) = system.check(&faces, x, &b);
        let tolerance = tolerances.imbalance_for(balance.inflow, magnitude)?;
        Ok::<_, VoxelError>((balance.imbalance, tolerance))
    };
    let mut imbalance_tolerance = tolerances.imbalance;
    let mut x = Pair::zero(voxels, nodes);
    let mut iterations = 0;
    let mut residual = 0.0;
    if b_norm > 0.0 {
        let mut r = b.clone();
        let mut z = Pair::zero(voxels, nodes);
        let mut q = Pair::zero(voxels, nodes);
        preconditioner.apply(&system, &r, &mut z);
        let mut p = z.clone();
        let mut rz = r.dot(&z);
        // The true relative residual at the start of the current window.
        let mut window_start = 1.0;
        let mut convergence = Convergence::default();
        // The error of a solve that `what` at `x`, with its true relative residual (past the
        // residual's convergence the recurrence's departs from it).
        let fail = |what: String, x: &Pair| {
            let mut ax = Pair::zero(voxels, nodes);
            system.apply(x, &mut ax, &mut vec![0.0; wells]);
            let mut true_r = b.clone();
            true_r.add_scaled(-1.0, &ax);
            let residual = true_r.dot(&true_r).sqrt() / b_norm;
            match check(x) {
                Ok((imbalance, tolerance)) => VoxelError::Solver(format!(
                    "the perfusion's conjugate gradient {what}: relative residual {residual:e}, \
                     imbalance {imbalance:e}, tolerance {rtol:e}, imbalance tolerance \
                     {tolerance:e}"
                )),
                Err(e) => e,
            }
        };
        loop {
            iterations += 1;
            system.apply(&p, &mut q, &mut sums);
            let pq = p.dot(&q);
            if !(pq > 0.0 && pq.is_finite()) {
                let what = format!("broke down at iteration {iterations} (p A p = {pq:e})");
                return Err(fail(what, &x));
            }
            let alpha = rz / pq;
            x.add_scaled(alpha, &p);
            r.add_scaled(-alpha, &q);
            let window_end = iterations % STAGNATION_WINDOW == 0;
            let recurrence = r.dot(&r).sqrt();
            let converged = convergence.residual_converged();
            if recurrence <= rtol * b_norm || window_end || converged {
                // The true residual into `z` (rewritten by the preconditioner below). It
                // replaces the recurrence's before the residual's convergence and at the ends of
                // the windows; past the convergence the recurrence goes on, its conjugacy kept.
                system.apply(&x, &mut q, &mut sums);
                z.t.copy_from_slice(&b.t);
                z.n.copy_from_slice(&b.n);
                z.add_scaled(-1.0, &q);
                residual = z.dot(&z).sqrt() / b_norm;
                if window_end || !converged {
                    std::mem::swap(&mut r, &mut z);
                }
                let balance = (residual <= rtol).then(|| check(&x)).transpose()?;
                log::debug!(
                    "perfusion on the CPU, iteration {iterations}: recurrence residual {:e}, true \
                     residual {residual:e}, imbalance {}",
                    recurrence / b_norm,
                    checked(balance)
                );
                if let Some((_, tolerance)) = balance {
                    imbalance_tolerance = tolerance;
                }
                let solver = "the perfusion's conjugate gradient";
                if convergence.step(solver, iterations, residual, balance)? {
                    break;
                }
                // Past the residual's convergence the imbalance's window ([`Convergence`]) and
                // MAX_ITERATIONS bound the solve.
                if window_end && !convergence.residual_converged() {
                    if residual > STAGNATION_FACTOR * window_start {
                        let what = format!(
                            "stagnated at iteration {iterations}: the residual fell from \
                             {window_start:e} by less than a factor {STAGNATION_FACTOR} over \
                             {STAGNATION_WINDOW} iterations"
                        );
                        return Err(fail(what, &x));
                    }
                    window_start = residual;
                }
            } else {
                log::debug!(
                    "perfusion on the CPU, iteration {iterations}: recurrence residual {:e}",
                    recurrence / b_norm
                );
            }
            if iterations == MAX_ITERATIONS {
                let what = format!("did not converge in {MAX_ITERATIONS} iterations");
                return Err(fail(what, &x));
            }
            preconditioner.apply(&system, &r, &mut z);
            let rz_next = r.dot(&z);
            p.scale_and_add(rz_next / rz, &z);
            rz = rz_next;
        }
    }
    let mut solution = solution(
        problem,
        &system.tissue,
        &faces,
        x,
        iterations,
        residual,
        imbalance_tolerance,
    );
    solution.face_flux = face_fluxes(problem, &solution.tissue_pa);
    Ok(solution)
}

/// An imbalance and its tolerance for the log, or that it was not checked.
pub(crate) fn checked(balance: Option<(f64, f64)>) -> String {
    balance.map_or_else(
        || "not checked".to_string(),
        |(imbalance, tolerance)| format!("{imbalance:e} (tolerance {tolerance:e})"),
    )
}

/// The pressure of voxel `i` with the free voxels at `x_t`: a bead voxel's its bead's, a voxel
/// that is no unknown NaN.
fn pressure(problem: &PerfusionProblem, tissue: &Tissue, x_t: &[f64], i: usize) -> f64 {
    match problem.bead_tag.get(i).copied().unwrap_or(0) {
        0 if tissue.diag[i] > 0.0 => x_t[i],
        0 => f64::NAN,
        tag => problem.bead_pa[tag as usize],
    }
}

/// The solution of the pressures `x`: the voxels' pressures and the flows from them, but the
/// faces' ([`face_fluxes`]), which it leaves empty.
pub(crate) fn solution(
    problem: &PerfusionProblem,
    tissue: &Tissue,
    faces: &BeadFaces,
    x: Pair,
    iterations: u32,
    residual: f64,
    imbalance_tolerance: f64,
) -> PerfusionSolution {
    let grid = &problem.grid;
    let [nx, ny, _] = grid.dims;
    let layer = nx * ny;
    let mut tissue_pa = vec![0.0; grid.len()];
    tissue_pa
        .par_chunks_mut(layer)
        .enumerate()
        .for_each(|(k, out)| {
            for (n, p) in out.iter_mut().enumerate() {
                *p = pressure(problem, tissue, &x.t, n + layer * k);
            }
        });
    let terminal_flow = terminal_flows(problem, &x.n, &tissue_pa);
    let pressures = Pressures {
        tissue_pa: tissue_pa.into(),
        node_pa: x.n,
        terminal_flow,
    };
    solution_of(
        problem,
        faces,
        tissue.source,
        pressures,
        iterations,
        residual,
        imbalance_tolerance,
    )
}

/// The pressures of a solution and the flows of its terminals ([`solution_of`]).
pub(crate) struct Pressures {
    /// [`PerfusionSolution::tissue_pa`].
    pub(crate) tissue_pa: Arc<[f64]>,
    /// [`PerfusionSolution::node_pa`].
    pub(crate) node_pa: Vec<f64>,
    /// [`PerfusionSolution::terminal_flow`] ([`terminal_flows`]).
    pub(crate) terminal_flow: Vec<f64>,
}

/// The solution of the voxels' and nodes' pressures and the terminals' flows of `pressures`: the
/// edges', roots' and beads' flows from them, the faces' ([`face_fluxes`]) left empty, and the
/// imbalance with the volume source's flow `source` into the domain ([`Tissue::source`]).
pub(crate) fn solution_of(
    problem: &PerfusionProblem,
    faces: &BeadFaces,
    source: f64,
    pressures: Pressures,
    iterations: u32,
    residual: f64,
    imbalance_tolerance: f64,
) -> PerfusionSolution {
    let Pressures {
        tissue_pa,
        node_pa,
        terminal_flow,
    } = pressures;
    let graph = &problem.graph;
    let edge_flow = (graph.edges.iter())
        .map(|e| e.conductance * (node_pa[e.a as usize] - node_pa[e.b as usize]))
        .collect();
    let root_flow = root_flows(problem, &node_pa);
    // The voxels of the bead faces are unknowns: their pressures are their values.
    let bead_flow = faces.flows(&faces.gather(&tissue_pa));
    let flows = root_flow.iter().chain(&bead_flow).copied();
    let imbalance = balance::balance_of(balance::boundary(flows, source)).imbalance;
    PerfusionSolution {
        tissue_pa,
        node_pa,
        face_flux: Default::default(),
        edge_flow,
        bead_flow,
        root_flow,
        terminal_flow,
        iterations,
        residual,
        imbalance,
        imbalance_tolerance,
        volume_source: problem.volume_source.clone(),
        well_links: None,
    }
}

/// The flow through each voxel's face towards `+x`, `+y` and `+z` of `problem` with the voxels'
/// pressures `tissue_pa` ([`PerfusionSolution::face_flux`]): `g (p_v - p_w)` of the face's
/// conductance, 0 for a closed face and past the grid, one layer of voxels at a time on the
/// threads of the rayon pool.
pub(crate) fn face_fluxes(problem: &PerfusionProblem, tissue_pa: &[f64]) -> [Vec<f64>; 3] {
    let grid = &problem.grid;
    let [nx, ny, _] = grid.dims;
    let layer = nx * ny;
    std::array::from_fn(|d| {
        let stride = [1, nx, layer][d];
        let mut flux = vec![0.0; grid.len()];
        if layer == 0 {
            return flux;
        }
        flux.par_chunks_mut(layer).enumerate().for_each(|(k, out)| {
            for (n, q) in out.iter_mut().enumerate() {
                let at = n + layer * k;
                let g = problem.face_g[d][at];
                if g != 0.0 && grid.ijk(at)[d] + 1 < grid.dims[d] {
                    *q = g * (tissue_pa[at] - tissue_pa[at + stride]);
                }
            }
        });
        flux
    })
}

/// The Darcy velocity along `axis` at the centre of each voxel of `problem` with the voxels'
/// pressures `tissue_pa`, um/s, a value per voxel: the mean of the flows through the voxel's two
/// faces along the axis (each `g (p_v - p_w)` towards `+axis`, as `PerfusionSolution::face_flux`
/// holds them, 0 through a closed face and past the grid) over a face's area `h^2`, so positive
/// along `+axis`; NaN outside the tissue (a tissue fraction of 0) and in a voxel a bead holds at
/// its pressure, where the vessel holds the blood. Rounded to `f32` once made; on the threads of
/// the rayon pool, one layer of voxels at a time, the same on any number of them.
///
/// # Panics
///
/// Where `axis` is not 0, 1 or 2, or `tissue_pa` is not a value per voxel.
pub fn velocity(problem: &PerfusionProblem, tissue_pa: &[f64], axis: usize) -> Vec<f32> {
    let grid = &problem.grid;
    assert!(axis < 3, "the axis {axis} is not 0, 1 or 2");
    assert_eq!(tissue_pa.len(), grid.len(), "a pressure per voxel");
    let [nx, ny, _] = grid.dims;
    let layer = nx * ny;
    let stride = [1, nx, layer][axis];
    let n = grid.dims[axis];
    let face_g = &problem.face_g[axis];
    let fractions = &problem.fractions;
    let area = grid.voxel_um * grid.voxel_um;
    // The flow through the face of voxel `at` towards `+axis`, its position `i` along the axis.
    let flow = |at: usize, i: usize| {
        let g = face_g[at];
        if g != 0.0 && i + 1 < n {
            g * (tissue_pa[at] - tissue_pa[at + stride])
        } else {
            0.0
        }
    };
    let mut v = vec![f32::NAN; grid.len()];
    if layer == 0 {
        return v;
    }
    v.par_chunks_mut(layer).enumerate().for_each(|(k, out)| {
        for (m, value) in out.iter_mut().enumerate() {
            let at = m + layer * k;
            let held = problem.bead_tag.get(at).is_some_and(|&t| t != 0);
            if fractions.tissue(at) <= 0.0 || held {
                continue;
            }
            let i = [m % nx, m / nx, k][axis];
            let into = if i > 0 { flow(at - stride, i - 1) } else { 0.0 };
            *value = (0.5 * (into + flow(at, i)) / area) as f32;
        }
    });
    v
}

/// The Darcy velocities along x, y and z ([`velocity`]).
pub fn velocities(problem: &PerfusionProblem, tissue_pa: &[f64]) -> [Vec<f32>; 3] {
    std::array::from_fn(|axis| velocity(problem, tissue_pa, axis))
}

/// Each well's node and the sum of its links' conductances ([`crate::Well::total`]), which the
/// tree solve holds its node by ([`TreeSolver::new`]).
pub(crate) fn held(problem: &PerfusionProblem) -> Vec<(u32, f64)> {
    (problem.wells.wells().iter())
        .map(|well| (well.node, well.total))
        .collect()
}

/// The flow from each terminal's node into the tissue with the nodes at `node_pa` and the voxels
/// at `tissue_pa`: its well's ([`well_flows_out`]), in the order of
/// [`crate::VesselGraph::terminals`].
pub(crate) fn terminal_flows(
    problem: &PerfusionProblem,
    node_pa: &[f64],
    tissue_pa: &[f64],
) -> Vec<f64> {
    let sums = well_flows_out(problem, node_pa, tissue_pa);
    let mut terminal_flow = vec![0.0; problem.graph.terminals.len()];
    for (well, sum) in problem.wells.wells().iter().zip(sums) {
        terminal_flow[well.terminal as usize] += sum;
    }
    terminal_flow
}

/// The flow from each well's node into the tissue with the nodes at `node_pa` and the voxels at
/// `tissue_pa`: its links' flows `g (p_node - p_voxel)` summed in the shape of every ball sum
/// ([`crate::wells::ball_sum`]), the wells on the threads of the rayon pool.
pub(crate) fn well_flows_out(
    problem: &PerfusionProblem,
    node_pa: &[f64],
    tissue_pa: &[f64],
) -> Vec<f64> {
    let tissue = &problem.fractions;
    let wells = problem.wells.wells();
    (0..wells.len())
        .into_par_iter()
        .map_init(BallSum::default, |scratch, w| {
            let p = node_pa[wells[w].node as usize];
            (problem.wells).sum_links(w, tissue, scratch, |v, g| g * (p - tissue_pa[v]))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The solver's name in the errors of these tests.
    const SOLVER: &str = "a test's conjugate gradient";

    /// The tolerance of the imbalance in these tests.
    const TOLERANCE: f64 = 1e-9;

    /// Steps a [`Convergence`] through `imbalances` from iteration `first` on, each with its
    /// residual within its tolerance: the step's outcome at each iteration until the first that
    /// stops (an `Ok(true)` or an error).
    fn run(first: u32, imbalances: &[f64]) -> (u32, Result<bool, VoxelError>) {
        let mut convergence = Convergence::default();
        for (k, &imbalance) in imbalances.iter().enumerate() {
            let iteration = first + k as u32;
            let outcome = convergence.step(SOLVER, iteration, 1e-12, Some((imbalance, TOLERANCE)));
            if !matches!(outcome, Ok(false)) {
                return (iteration, outcome);
            }
        }
        panic!("no iteration of {imbalances:?} stopped the solve");
    }

    #[test]
    fn a_falling_imbalance_keeps_the_solve_going_until_it_is_met() {
        // From 1e-6 at a factor 0.4 per iteration, past 10 iterations after the first, as set
        // 10000 at 100 um (12 iterations from 6.0e-6 at the residual's convergence).
        let imbalances: Vec<f64> = (0..30).map(|k| 1e-6 * 0.4f64.powi(k)).collect();
        let (iteration, outcome) = run(11, &imbalances);
        assert!(matches!(outcome, Ok(true)), "{outcome:?}");
        // 1e-6 0.4^8 = 6.6e-10, the first within 1e-9.
        assert_eq!(iteration, 11 + 8);
    }

    #[test]
    fn an_early_rise_does_not_end_the_solve() {
        // The imbalance of set 10000 rises for a few iterations after the residual's convergence
        // before it falls; the window starts at the first check.
        let imbalances = [
            6.0e-6, 1.1e-6, 1.2e-7, 2.8e-7, 3.0e-7, 2.1e-7, 1.3e-7, 7.7e-8, 3.7e-8, 1.5e-8, 5.3e-9,
            2.2e-9, 9e-10,
        ];
        let (iteration, outcome) = run(11, &imbalances);
        assert!(matches!(outcome, Ok(true)), "{outcome:?}");
        assert_eq!(iteration, 23);
    }

    #[test]
    fn a_plateau_fails_ten_iterations_after_its_best() {
        let imbalances = [
            1e-7, 1e-8, 5e-9, 5e-9, 5e-9, 5e-9, 5e-9, 5e-9, 5e-9, 5e-9, 5e-9, 5e-9, 5e-9, 5e-9,
            5e-9,
        ];
        let (iteration, outcome) = run(4, &imbalances);
        let Err(VoxelError::Imbalance {
            first,
            fell,
            best,
            more,
            imbalance,
            tolerance,
            ..
        }) = outcome
        else {
            panic!("{outcome:?}")
        };
        assert_eq!((first, fell, best, more), (4, 6, 6, IMBALANCE_ITERATIONS));
        assert_eq!(iteration, best + IMBALANCE_ITERATIONS);
        assert_eq!((imbalance, tolerance), (5e-9, TOLERANCE));
    }

    #[test]
    fn a_slow_creep_fails_after_the_window() {
        // A factor 0.95 per iteration lowers the imbalance every iteration but never below 0.9
        // times the lowest before it: the solve stops 10 iterations after the first check,
        // naming the lowest iterate, the last.
        let imbalances: Vec<f64> = (0..100).map(|k| 1e-7 * 0.95f64.powi(k)).collect();
        let (iteration, outcome) = run(7, &imbalances);
        let Err(VoxelError::Imbalance {
            fell,
            best,
            imbalance,
            ..
        }) = outcome
        else {
            panic!("{outcome:?}")
        };
        assert_eq!(fell, 7);
        assert_eq!(iteration, 7 + IMBALANCE_ITERATIONS);
        assert_eq!(best, iteration);
        assert_eq!(imbalance, imbalances[IMBALANCE_ITERATIONS as usize]);
    }

    #[test]
    fn noise_on_a_floor_ends_the_solve() {
        // Values scattered by a few percent around 2e-9 above the tolerance: some are new lows,
        // none by the factor 0.9.
        let floor = [
            2.0e-9, 1.97e-9, 2.05e-9, 1.95e-9, 2.02e-9, 1.93e-9, 2.1e-9, 1.92e-9, 1.99e-9, 1.91e-9,
            2.0e-9, 1.9e-9, 2.0e-9,
        ];
        let mut imbalances = vec![1e-6, 1e-7, 1e-8];
        imbalances.extend(floor);
        let (iteration, outcome) = run(20, &imbalances);
        let Err(VoxelError::Imbalance {
            fell,
            best,
            imbalance,
            ..
        }) = outcome
        else {
            panic!("{outcome:?}")
        };
        // The last fall by the factor: 1e-8 to 2e-9 at iteration 23.
        assert_eq!(fell, 23);
        assert_eq!(iteration, 33);
        assert_eq!((best, imbalance), (32, 1.91e-9));
    }
}
