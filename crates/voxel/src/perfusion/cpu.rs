//! The perfusion solve on the CPU: the preconditioned conjugate gradient in double over the
//! tissue's voxels and the trees' nodes, on the threads of the rayon pool it runs in.
//!
//! Every reduction adds blocks of entries one after the other and the blocks' sums in their
//! order ([`sum_blocks`]), every other operation is per entry: the solve is the same bit for bit
//! on any number of threads.

use rayon::prelude::*;

use super::multigrid::Multigrid;
use super::tree::TreeSolver;
use super::{BLOCK, PerfusionSolution, Tissue, sum_blocks};
use crate::{PerfusionProblem, VoxelError};

/// The most iterations of the conjugate gradient.
pub(crate) const MAX_ITERATIONS: u32 = 2000;

/// The sum of the well conductances of each voxel of `problem`, the wells added in their order;
/// empty where the problem has no wells.
pub(crate) fn well_diagonal(problem: &PerfusionProblem) -> Vec<f64> {
    if problem.wells.is_empty() {
        return Vec::new();
    }
    let mut g_sum = vec![0.0; problem.grid.len()];
    for well in &problem.wells {
        for (&v, &g) in well.voxels.iter().zip(&well.g) {
            g_sum[v as usize] += g;
        }
    }
    g_sum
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
    /// The wells of each voxel: the node and the conductance, the wells in their order; `None`
    /// where the problem has no wells.
    voxel_wells: Option<Rows>,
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
        for well in &problem.wells {
            diag[well.node as usize] += well.g.iter().sum::<f64>();
        }
        Nodes { edges, diag, rhs }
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
        let voxel_wells = (!problem.wells.is_empty()).then(|| {
            let couplings = (problem.wells.iter()).flat_map(|well| {
                (well.voxels.iter().zip(&well.g)).map(move |(&v, &g)| (v, well.node, g))
            });
            Rows::new(problem.grid.len(), couplings)
        });
        System {
            problem,
            tissue,
            voxel_wells,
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
        if let Some(rows) = &self.voxel_wells {
            out.par_chunks_mut(BLOCK).enumerate().for_each(|(b, out)| {
                for (n, out) in out.iter_mut().enumerate() {
                    for &(node, g) in rows.row(b * BLOCK + n) {
                        *out += g * x_n[node as usize];
                    }
                }
            });
        }
    }

    /// Each well's flow `sum g x_t` from the voxels at `x_t` into its node, into `sums` (a value
    /// per well), the wells on the threads of the rayon pool.
    fn well_sums(&self, x_t: &[f64], sums: &mut [f64]) {
        (sums.par_iter_mut().zip(&self.problem.wells)).for_each(|(sum, well)| {
            *sum = (well.voxels.iter().zip(&well.g))
                .map(|(&v, &g)| g * x_t[v as usize])
                .sum();
        });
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
        let wells = self.voxel_wells.as_ref();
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
                    for &(node, g) in wells.map_or(&[][..], |rows| rows.row(at)) {
                        from_wells += g * x.n[node as usize];
                    }
                    y[i + nx * j] = d * x.t[at] - off - from_wells;
                }
            }
        });
        self.nodes.apply(&x.n, &mut y.n);
        // The wells' flows into the nodes, `-A_nt x_t`, in the wells' order.
        self.well_sums(&x.t, sums);
        for (well, sum) in self.problem.wells.iter().zip(&*sums) {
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
        let has_wells = system.voxel_wells.is_some();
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
            system.well_sums(&z.t, &mut self.sums);
            for (well, sum) in system.problem.wells.iter().zip(&self.sums) {
                self.rhs_n[well.node as usize] += sum;
            }
            self.tree.solve_in_place(&mut self.rhs_n, &mut z.n);
        }
    }
}

/// The iterations over which the true residual must fall by [`STAGNATION_FACTOR`]: it is
/// recomputed every so many iterations, and the solve stops where it has not fallen so.
pub(crate) const STAGNATION_WINDOW: u32 = 50;

/// The factor by which the true residual must fall over [`STAGNATION_WINDOW`] iterations.
pub(crate) const STAGNATION_FACTOR: f64 = 0.9;

/// The steady perfusion of `problem` on the threads of the rayon pool it runs in, converged at
/// a relative residual and an imbalance of at most `rtol` ([`super::solve`]).
///
/// The true residual `b - A x` is computed where the recurrence's falls to `rtol` and every
/// [`STAGNATION_WINDOW`] iterations, and replaces the recurrence's; the imbalance only where the
/// true residual is within `rtol`. The solve stops with [`VoxelError::Solver`] where the true
/// residual has not fallen by [`STAGNATION_FACTOR`] over the last window, where the conjugate
/// gradient breaks down, and after [`MAX_ITERATIONS`].
pub(crate) fn solve(
    problem: &PerfusionProblem,
    rtol: f64,
) -> Result<PerfusionSolution, VoxelError> {
    let mut system = System::new(problem);
    let tree = TreeSolver::new(&problem.graph, &problem.wells, &problem.root_pa)?;
    let multigrid = Multigrid::of(problem, &system.tissue);
    // Only the multigrid restricts the parts of the diagonal.
    system.tissue.held = Vec::new();
    system.tissue.well = Vec::new();
    let (voxels, nodes) = (problem.grid.len(), problem.graph.nodes.len());
    let wells = problem.wells.len();
    let mut preconditioner = Preconditioner {
        tree,
        multigrid,
        rhs_t: vec![
            0.0;
            if system.voxel_wells.is_some() {
                voxels
            } else {
                0
            }
        ],
        rhs_n: vec![0.0; nodes],
        first_n: vec![0.0; nodes],
        sums: vec![0.0; wells],
    };
    let mut sums = vec![0.0; wells];

    let b = system.rhs();
    let b_norm = b.dot(&b).sqrt();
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
        let fail = |what: String, residual: f64, x: &Pair, system: &System| {
            let imbalance = imbalance(problem, &system.tissue, x);
            VoxelError::Solver(format!(
                "the perfusion's conjugate gradient {what}: relative residual {residual:e}, \
                 imbalance {imbalance:e}, tolerance {rtol:e}"
            ))
        };
        loop {
            iterations += 1;
            system.apply(&p, &mut q, &mut sums);
            let pq = p.dot(&q);
            if !(pq > 0.0 && pq.is_finite()) {
                let what = format!("broke down at iteration {iterations} (p A p = {pq:e})");
                return Err(fail(what, r.dot(&r).sqrt() / b_norm, &x, &system));
            }
            let alpha = rz / pq;
            x.add_scaled(alpha, &p);
            r.add_scaled(-alpha, &q);
            let window_end = iterations % STAGNATION_WINDOW == 0;
            if r.dot(&r).sqrt() <= rtol * b_norm || window_end {
                // The true residual into `z` (rewritten by the preconditioner below), then it
                // replaces the recurrence's.
                system.apply(&x, &mut q, &mut sums);
                z.t.copy_from_slice(&b.t);
                z.n.copy_from_slice(&b.n);
                z.add_scaled(-1.0, &q);
                std::mem::swap(&mut r, &mut z);
                residual = r.dot(&r).sqrt() / b_norm;
                if residual <= rtol && imbalance(problem, &system.tissue, &x) <= rtol {
                    break;
                }
                if window_end {
                    if residual > STAGNATION_FACTOR * window_start {
                        let what = format!(
                            "stagnated at iteration {iterations}: the residual fell from \
                             {window_start:e} by less than a factor {STAGNATION_FACTOR} over \
                             {STAGNATION_WINDOW} iterations"
                        );
                        return Err(fail(what, residual, &x, &system));
                    }
                    window_start = residual;
                }
            }
            if iterations == MAX_ITERATIONS {
                let what = format!("did not converge in {MAX_ITERATIONS} iterations");
                return Err(fail(what, r.dot(&r).sqrt() / b_norm, &x, &system));
            }
            preconditioner.apply(&system, &r, &mut z);
            let rz_next = r.dot(&z);
            p.scale_and_add(rz_next / rz, &z);
            rz = rz_next;
        }
    }
    Ok(solution(problem, &system.tissue, x, iterations, residual))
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

/// The flow out of the beads of each tag into the voxels around them with the free voxels at
/// `x_t` ([`PerfusionSolution::bead_flow`]): each layer's sums on the threads of the rayon pool,
/// added in the layers' order. Empty without beads.
fn bead_flows(problem: &PerfusionProblem, tissue: &Tissue, x_t: &[f64]) -> Vec<f64> {
    if problem.bead_tag.is_empty() {
        return Vec::new();
    }
    let grid = &problem.grid;
    let [nx, ny, nz] = grid.dims;
    let layer = nx * ny;
    let stride = [1, nx, layer];
    let tags = &problem.bead_tag;
    let layers: Vec<[f64; 3]> = (0..nz)
        .into_par_iter()
        .map(|k| {
            let mut sums = [0.0; 3];
            for j in 0..ny {
                for i in 0..nx {
                    let at = i + nx * j + layer * k;
                    let ijk = [i, j, k];
                    for d in 0..3 {
                        let g = problem.face_g[d][at];
                        if ijk[d] + 1 == grid.dims[d] || g == 0.0 {
                            continue;
                        }
                        let next = at + stride[d];
                        let (a, b) = (tags[at], tags[next]);
                        if a == b {
                            continue;
                        }
                        let flux = g
                            * (pressure(problem, tissue, x_t, at)
                                - pressure(problem, tissue, x_t, next));
                        if a != 0 {
                            sums[a as usize - 1] += flux;
                        }
                        if b != 0 {
                            sums[b as usize - 1] -= flux;
                        }
                    }
                }
            }
            sums
        })
        .collect();
    let mut total = vec![0.0; 3];
    for sums in layers {
        for (total, sum) in total.iter_mut().zip(sums) {
            *total += sum;
        }
    }
    total
}

/// The flow from each root's Dirichlet point into its node with the nodes at `x_n`.
fn root_flows(problem: &PerfusionProblem, x_n: &[f64]) -> Vec<f64> {
    (problem.graph.roots.iter().zip(&problem.root_pa))
        .map(|(root, pa)| root.conductance * (pa - x_n[root.node as usize]))
        .collect()
}

/// `|inflow - outflow| / inflow` of `flows` into the domain, 0 where nothing flows.
fn imbalance_of(flows: impl Iterator<Item = f64>) -> f64 {
    let (mut inflow, mut outflow) = (0.0, 0.0);
    for q in flows {
        if q > 0.0 {
            inflow += q;
        } else {
            outflow -= q;
        }
    }
    if inflow == 0.0 && outflow == 0.0 {
        0.0
    } else {
        (inflow - outflow).abs() / inflow
    }
}

/// The imbalance of the roots' and beads' flows with the pressures `x`.
pub(crate) fn imbalance(problem: &PerfusionProblem, tissue: &Tissue, x: &Pair) -> f64 {
    let roots = root_flows(problem, &x.n);
    let beads = bead_flows(problem, tissue, &x.t);
    imbalance_of(roots.into_iter().chain(beads))
}

/// The solution of the pressures `x`: the voxels' pressures and the flows from them.
pub(crate) fn solution(
    problem: &PerfusionProblem,
    tissue: &Tissue,
    x: Pair,
    iterations: u32,
    residual: f64,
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
    let face_flux = std::array::from_fn(|d| {
        let stride = [1, nx, layer][d];
        let mut flux = vec![0.0; grid.len()];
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
    });
    let graph = &problem.graph;
    let edge_flow = (graph.edges.iter())
        .map(|e| e.conductance * (x.n[e.a as usize] - x.n[e.b as usize]))
        .collect();
    let well_flow: Vec<Vec<f64>> = (problem.wells.iter())
        .map(|well| {
            let p = x.n[well.node as usize];
            (well.voxels.iter().zip(&well.g))
                .map(|(&v, &g)| g * (p - tissue_pa[v as usize]))
                .collect()
        })
        .collect();
    let mut terminal_flow = vec![0.0; graph.terminals.len()];
    for (well, flows) in problem.wells.iter().zip(&well_flow) {
        terminal_flow[well.terminal as usize] += flows.iter().sum::<f64>();
    }
    let root_flow = root_flows(problem, &x.n);
    let bead_flow = bead_flows(problem, tissue, &x.t);
    let imbalance = imbalance_of(root_flow.iter().chain(&bead_flow).copied());
    PerfusionSolution {
        tissue_pa,
        node_pa: x.n,
        face_flux,
        edge_flow,
        well_flow,
        bead_flow,
        root_flow,
        terminal_flow,
        iterations,
        residual,
        imbalance,
    }
}
