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
const MAX_ITERATIONS: u32 = 2000;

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
struct Rows {
    /// The start of each row and the end of the last.
    offsets: Vec<usize>,
    /// The couplings, row after row.
    entries: Vec<(u32, f64)>,
}

impl Rows {
    /// The rows of `n` unknowns from the couplings `(row, other, g)`, each row's in the order
    /// given.
    fn new(n: usize, couplings: impl Iterator<Item = (u32, u32, f64)> + Clone) -> Rows {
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
    fn row(&self, i: usize) -> &[(u32, f64)] {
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
    /// The edges of each node: the other node and the edge's conductance.
    node_edges: Rows,
    /// The diagonal of each node: its edges, roots and wells.
    node_diag: Vec<f64>,
    /// The roots' flow into each node with the nodes at 0: conductance times root pressure.
    node_rhs: Vec<f64>,
}

/// A vector of the system: a value per voxel (0 where the voxel is no unknown) and per node.
#[derive(Debug, Clone, PartialEq)]
struct Pair {
    /// The voxels' values.
    t: Vec<f64>,
    /// The nodes' values.
    n: Vec<f64>,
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
        let dot = |a: &[f64], b: &[f64]| {
            sum_blocks(a.len(), |range| {
                a[range.clone()]
                    .iter()
                    .zip(&b[range])
                    .map(|(x, y)| x * y)
                    .sum()
            })
        };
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

impl<'a> System<'a> {
    /// The system of `problem`.
    fn new(problem: &'a PerfusionProblem) -> System<'a> {
        let tissue = Tissue::new(problem, well_diagonal(problem));
        let graph = &problem.graph;
        let voxel_wells = (!problem.wells.is_empty()).then(|| {
            let couplings = (problem.wells.iter()).flat_map(|well| {
                (well.voxels.iter().zip(&well.g)).map(move |(&v, &g)| (v, well.node, g))
            });
            Rows::new(problem.grid.len(), couplings)
        });
        let edges = (graph.edges.iter())
            .flat_map(|e| [(e.a, e.b, e.conductance), (e.b, e.a, e.conductance)]);
        let node_edges = Rows::new(graph.nodes.len(), edges);
        let mut node_diag: Vec<f64> = (0..graph.nodes.len())
            .map(|v| node_edges.row(v).iter().map(|&(_, g)| g).sum())
            .collect();
        let mut node_rhs = vec![0.0; graph.nodes.len()];
        for (root, &pa) in graph.roots.iter().zip(&problem.root_pa) {
            node_diag[root.node as usize] += root.conductance;
            node_rhs[root.node as usize] += root.conductance * pa;
        }
        for well in &problem.wells {
            node_diag[well.node as usize] += well.g.iter().sum::<f64>();
        }
        System {
            problem,
            tissue,
            voxel_wells,
            node_edges,
            node_diag,
            node_rhs,
        }
    }

    /// The right-hand side: the beads' flows into the voxels, the roots' into the nodes.
    fn rhs(&self) -> Pair {
        Pair {
            t: self.tissue.rhs.clone(),
            n: self.node_rhs.clone(),
        }
    }

    /// The flow into each voxel from the nodes at `x_n` through the wells, plus `add`: `add -
    /// A_tn x_n`, the wells of a voxel in their order.
    fn wells_into_voxels(&self, add: &[f64], x_n: &[f64]) -> Vec<f64> {
        let mut out = add.to_vec();
        if let Some(rows) = &self.voxel_wells {
            out.par_chunks_mut(BLOCK).enumerate().for_each(|(b, out)| {
                for (n, out) in out.iter_mut().enumerate() {
                    for &(node, g) in rows.row(b * BLOCK + n) {
                        *out += g * x_n[node as usize];
                    }
                }
            });
        }
        out
    }

    /// The flow into each node from the voxels at `x_t` through its wells, plus `add`: `add -
    /// A_nt x_t`, the wells added to their nodes in their order.
    fn wells_into_nodes(&self, add: &[f64], x_t: &[f64]) -> Vec<f64> {
        let wells = &self.problem.wells;
        let sums: Vec<f64> = (wells.par_iter())
            .map(|well| {
                (well.voxels.iter().zip(&well.g))
                    .map(|(&v, &g)| g * x_t[v as usize])
                    .sum()
            })
            .collect();
        let mut out = add.to_vec();
        for (well, sum) in wells.iter().zip(sums) {
            out[well.node as usize] += sum;
        }
        out
    }

    /// `A x`: a voxel that is no unknown is an identity row.
    fn apply(&self, x: &Pair, y: &mut Pair) {
        let grid = &self.problem.grid;
        let [nx, ny, nz] = grid.dims;
        let layer = nx * ny;
        let stride = [1, nx, layer];
        let face_g = &self.problem.face_g;
        let diag = &self.tissue.diag;
        // The wells' flows into the voxels, `-A_tn x_n`, then the voxels' rows on them.
        let wells = (self.voxel_wells.as_ref())
            .map(|_| self.wells_into_voxels(&vec![0.0; x.t.len()], &x.n));
        y.t.par_chunks_mut(layer).enumerate().for_each(|(k, y)| {
            for j in 0..ny {
                for i in 0..nx {
                    let at = i + nx * j + layer * k;
                    let d = diag[at];
                    if d <= 0.0 {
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
                    let from_wells = wells.as_ref().map_or(0.0, |wells| wells[at]);
                    y[i + nx * j] = d * x.t[at] - off - from_wells;
                }
            }
        });
        let wells_into_nodes = self.wells_into_nodes(&vec![0.0; x.n.len()], &x.t);
        y.n.par_chunks_mut(BLOCK).enumerate().for_each(|(b, y)| {
            for (m, y) in y.iter_mut().enumerate() {
                let v = b * BLOCK + m;
                let off: f64 = (self.node_edges.row(v).iter())
                    .map(|&(u, g)| g * x.n[u as usize])
                    .sum();
                *y = self.node_diag[v] * x.n[v] - off - wells_into_nodes[v];
            }
        });
    }
}

/// The preconditioner: the symmetric block Gauss-Seidel sweep of a tree solve, a V-cycle of the
/// tissue and a tree solve.
struct Preconditioner {
    /// The trees' exact solve.
    tree: TreeSolver,
    /// The tissue's multigrid.
    multigrid: Multigrid,
}

impl Preconditioner {
    /// `z = M^-1 r` for the system `system`.
    fn apply(&mut self, system: &System, r: &Pair, z: &mut Pair) {
        let has_nodes = !r.n.is_empty();
        let rhs_t = if has_nodes {
            let first = self.tree.solve_homogeneous(r.n.clone());
            system.wells_into_voxels(&r.t, &first)
        } else {
            r.t.clone()
        };
        z.t.par_chunks_mut(BLOCK).for_each(|z| z.fill(0.0));
        self.multigrid.vcycle(&rhs_t, &mut z.t);
        if has_nodes {
            z.n = self
                .tree
                .solve_homogeneous(system.wells_into_nodes(&r.n, &z.t));
        }
    }
}

/// The steady perfusion of `problem` on the threads of the rayon pool it runs in, converged at
/// a relative residual and an imbalance of at most `rtol` ([`super::solve`]).
pub(crate) fn solve(
    problem: &PerfusionProblem,
    rtol: f64,
) -> Result<PerfusionSolution, VoxelError> {
    let system = System::new(problem);
    let tree = TreeSolver::new(&problem.graph, &problem.wells, &problem.root_pa)?;
    let multigrid = Multigrid::of(problem, &system.tissue);
    let mut preconditioner = Preconditioner { tree, multigrid };
    let (voxels, nodes) = (problem.grid.len(), problem.graph.nodes.len());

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
        loop {
            if iterations == MAX_ITERATIONS {
                let imbalance = imbalance(problem, &system.tissue, &x);
                return Err(VoxelError::Solver(format!(
                    "the perfusion's conjugate gradient did not converge in {MAX_ITERATIONS} \
                     iterations: relative residual {:e}, imbalance {imbalance:e}, tolerance \
                     {rtol:e}",
                    r.dot(&r).sqrt() / b_norm
                )));
            }
            iterations += 1;
            system.apply(&p, &mut q);
            let pq = p.dot(&q);
            if !(pq > 0.0 && pq.is_finite()) {
                return Err(VoxelError::Solver(format!(
                    "the perfusion's conjugate gradient broke down at iteration {iterations}: \
                     p A p = {pq:e}"
                )));
            }
            let alpha = rz / pq;
            x.add_scaled(alpha, &p);
            r.add_scaled(-alpha, &q);
            if r.dot(&r).sqrt() <= rtol * b_norm {
                // Checked against the true residual, which replaces the recurrence's.
                system.apply(&x, &mut q);
                let mut true_r = b.clone();
                true_r.add_scaled(-1.0, &q);
                residual = true_r.dot(&true_r).sqrt() / b_norm;
                if residual <= rtol && imbalance(problem, &system.tissue, &x) <= rtol {
                    break;
                }
                r = true_r;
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
fn imbalance(problem: &PerfusionProblem, tissue: &Tissue, x: &Pair) -> f64 {
    let roots = root_flows(problem, &x.n);
    let beads = bead_flows(problem, tissue, &x.t);
    imbalance_of(roots.into_iter().chain(beads))
}

/// The solution of the pressures `x`: the voxels' pressures and the flows from them.
fn solution(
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
