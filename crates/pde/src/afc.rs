//! Algebraic flux correction (Kuzmin): the low-order operator of a [`crate::Transport`] by
//! discrete upwinding on the edges of the mesh ([`Edges`]), and the limiter of the antidiffusive
//! fluxes which takes it back towards the Galerkin form where that keeps the local bounds
//! ([`Correction`]).
//!
//! The Galerkin operator of transport, `M u_t + K u` (`M` the consistent mass matrix, `K` the
//! advection and diffusion; the reaction is lumped in [`crate::Transport`] and stays out of
//! this), is split on the edges `ij` of the mesh, the pairs of nodes of a cell:
//!
//! - the low-order operator `M_L u_t + (K + D) u`, with the lumped mass `M_L` (the row sums of
//!   `M` on the diagonal) and the artificial diffusion `D`, the graph Laplacian of the edges with
//!   the coefficients `d_ij = max(k_ij, 0, k_ji)`: its off-diagonal entries `k_ij - d_ij` are not
//!   positive and its row sums are those of `K` (zero for a divergence free velocity), so with a
//!   positive shift it is an M-matrix, and a step of backward Euler keeps every value within the
//!   values around it (non-negative for non-negative data);
//! - the antidiffusive fluxes `f_ij = m_ij (du_i/dt - du_j/dt) + d_ij (u_i - u_j)` (`f_ji =
//!   -f_ij`), with which the low-order operator is the Galerkin one again:
//!   `M u_t + K u = M_L u_t + (K + D) u - sum_j f_ij`.
//!
//! The scheme takes the low-order operator and the limited fluxes `f*_ij` instead, `|f*_ij| <=
//! |f_ij|` of the same sign (monolithic convex limiting, Kuzmin 2020, "Monolithic convex limiting
//! for continuous finite element discretizations of hyperbolic conservation laws", CMAME 361):
//! the low-order steady terms of an edge written as `lambda_ij (ubar_ij - u_i)`, with the bar
//! state `ubar_ij = u_i + l_ij / lambda_ij (u_j - u_i)` between `u_i` and `u_j` (`l_ij = d_ij -
//! k_ij >= 0`, `lambda_ij = max(l_ij + l_ji, 2 d_ij)`), a flux keeps node `i` within its bounds
//! if `ubar_ij + f*_ij / lambda_ij` stays within them. The bounds of a node are fixed over a time
//! step ([`Correction::start_step`]); a step of backward Euler then makes each new value a convex
//! combination of its old value and states within the bounds: no value leaves them, and none
//! becomes negative while the bounds are not. Each flux enters the equations of both its nodes
//! with opposite signs, so the scheme conserves exactly as the Galerkin form does.
//!
//! The parts of a parallel run: the coefficients of the edges are summed over the cells of every
//! process (a section with dofs on the edges); each edge is evaluated by the process which owns
//! it; the bounds of a node are reduced over every process which has it. The discrete equations
//! do not depend on the partition.
//!
//! On the threads of a process ([`Parallel`]): each edge computes its flux (and its rooms) into
//! an array of one entry per edge, in blocks of [`AFC_BLOCK`] edges, and each node gathers what
//! its edges give it (the limited fluxes, the sums of Zalesak's limiter, the bounds from its
//! neighbours) in the order of its edges in [`NodeEdges`], in blocks of [`AFC_BLOCK`] nodes. No
//! two threads write one entry, and every sum of a node is in that fixed order, so the results
//! do not depend on the number of threads nor on the size of the blocks. The order of a node's
//! edges is that of the edges, the order in which the loop over the edges added them before the
//! threads: the sums are those of that loop, bit for bit.

pub(crate) mod device;

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use parallel::Parallel;
use petsc::{Dm, InsertMode, Vector};
use rayon::prelude::*;

use crate::{Discretization, PdeError, Result};

/// The edges or the nodes of a block of the work of the threads on the edges ([`crate::afc`]):
/// a block is about 10 (of nodes) to 30 (of edges) microseconds of work, enough to make the cost
/// of handing it to a thread small, and blocks enough per thread to even out the threads (on the
/// lobule of about 12,000 nodes and 35,000 edges, 12 of nodes and 35 of edges for 4 threads).
/// The results do not depend on it: the tests take blocks of 7 as well, through the `block` of
/// the loops.
pub(crate) const AFC_BLOCK: usize = 1024;

/// The edges of a [`Discretization`] which this process owns (each edge of the mesh on one
/// process), with the coefficients of the Galerkin operator between their nodes, summed over the
/// cells of every process.
#[derive(Debug)]
pub(crate) struct Edges {
    /// The entries of local vectors of the two nodes of each edge, `[i, j]` (in the order of
    /// the cone of the edge, the same on every process).
    ends: Vec<[usize; 2]>,
    /// `[k_ij, k_ji]` of the steady terms (advection and diffusion).
    steady: Vec<[f64; 2]>,
    /// `m_ij` of the mass term.
    mass: Vec<f64>,
    /// The number of entries of local vectors.
    node_count: usize,
    /// The edges of each entry of local vectors, made at their first use ([`Edges::nodes`]):
    /// only the finest level of a problem gathers, the coarser levels of its multigrid take
    /// their low-order operators from the edges alone.
    nodes: OnceLock<NodeEdges>,
}

/// The edges of each node of [`Edges`] (the entries of local vectors), a compressed sparse row
/// layout made once with the edges: those of node `n` are `edges[offsets[n]..offsets[n + 1]]`,
/// in increasing order of the edges, the order in which the node sums what they give it. An
/// entry is `2 e + side` for the edge `e = [i, j]`: `side` 0 where the node is `i`, 1 where it is
/// `j` (the node reads the sign of the flux of its edge from its entry, not from the edge); the
/// same entry of `neighbours` is the other end of the edge, for the bounds without a read of the
/// edge. In `u32`, half the memory of `usize`: a process has fewer than 2^31 edges.
#[derive(Debug)]
pub(crate) struct NodeEdges {
    offsets: Vec<u32>,
    edges: Vec<u32>,
    neighbours: Vec<u32>,
}

impl NodeEdges {
    /// The edges of each of the `nodes` nodes, of the edges with the ends `ends`.
    ///
    /// Panics if the entries do not fit in `u32` (2^31 edges or more).
    fn new(nodes: usize, ends: &[[usize; 2]]) -> NodeEdges {
        let small = |n: usize| u32::try_from(n).expect("fewer than 2^31 edges on a process");
        small(nodes);
        small(2 * ends.len());
        let mut offsets = vec![0; nodes + 1];
        for &[i, j] in ends {
            offsets[i + 1] += 1;
            offsets[j + 1] += 1;
        }
        for n in 0..nodes {
            offsets[n + 1] += offsets[n];
        }
        let mut next: Vec<u32> = offsets[..nodes].to_vec();
        let mut edges = vec![0; offsets[nodes] as usize];
        let mut neighbours = vec![0; edges.len()];
        for (e, &ends) in ends.iter().enumerate() {
            for (side, &n) in ends.iter().enumerate() {
                let k = next[n] as usize;
                edges[k] = small(2 * e + side);
                neighbours[k] = small(ends[1 - side]);
                next[n] += 1;
            }
        }
        NodeEdges {
            offsets,
            edges,
            neighbours,
        }
    }

    /// The number of nodes.
    fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    /// The entries of node `n`.
    fn range(&self, n: usize) -> std::ops::Range<usize> {
        self.offsets[n] as usize..self.offsets[n + 1] as usize
    }

    /// The edges of node `n`, in their order, with the side of the node: 0 where it is the
    /// first end, 1 where the second.
    fn of(&self, n: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.edges[self.range(n)]
            .iter()
            .map(|&entry| (entry as usize / 2, entry as usize % 2))
    }

    /// The other ends of the edges of node `n`, in their order.
    fn neighbours_of(&self, n: usize) -> impl Iterator<Item = usize> + '_ {
        self.neighbours[self.range(n)].iter().map(|&m| m as usize)
    }
}

/// The coefficients of an edge.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Edge {
    pub(crate) ends: [usize; 2],
    /// `d_ij = max(k_ij, 0, k_ji)`.
    pub(crate) diffusion: f64,
    /// `m_ij`.
    pub(crate) mass: f64,
    /// `l_ij = d_ij - k_ij` and `l_ji = d_ij - k_ji`, the coefficients of the low-order steady
    /// terms between the nodes (not negative).
    pub(crate) low: [f64; 2],
    /// `lambda_ij = max(l_ij + l_ji, 2 d_ij)`, the coefficient of the bar states.
    pub(crate) lambda: f64,
}

impl Edges {
    /// The edges of `disc` with the coefficients of the coordinate entries `rows[k]`, `cols[k]`
    /// (entries of local vectors) of the steady terms `steady` and of the mass term `mass` of
    /// the libCEED operator of a [`crate::Transport`] (the element matrices of the local cells,
    /// in the order of `CeedOperatorLinearAssembleSymbolic`): the entries of the cells of every
    /// process add up over a section with dofs on the edges ([`Dm::with_point_dofs`]).
    /// Collective.
    ///
    /// Errors (on every process): [`PdeError::Unsupported`] for an entry between two nodes which
    /// are not the ends of an edge (not P1 elements).
    pub(crate) fn new(
        disc: &Discretization,
        rows: &[i64],
        cols: &[i64],
        steady: &[f64],
        mass: &[f64],
    ) -> Result<Edges> {
        let dm = disc.dm();
        let edge_dm = dm.with_point_dofs(1, 3)?;
        let points = dm.depth_stratum(1)?;
        let mut by_ends = HashMap::with_capacity(points.len());
        let mut cones = Vec::with_capacity(points.len());
        let mut offsets = Vec::with_capacity(points.len());
        for edge in points.clone() {
            let cone = dm.cone(edge)?;
            let ends = [dm.local_dofs(cone[0])?.start, dm.local_dofs(cone[1])?.start];
            by_ends.insert(ends, (cones.len(), false));
            by_ends.insert([ends[1], ends[0]], (cones.len(), true));
            cones.push(ends);
            offsets.push(edge_dm.local_dofs(edge)?.start);
        }
        let mut local = Vector::create_local(&edge_dm)?;
        local.set(0.0)?;
        let mut missing = None;
        local.with_array_mut(|values| {
            for (k, (&r, &c)) in rows.iter().zip(cols).enumerate() {
                if r == c {
                    continue;
                }
                let (r, c) = (r as usize, c as usize);
                let Some(&(e, flipped)) = by_ends.get(&[r, c]) else {
                    missing.get_or_insert((r, c));
                    continue;
                };
                let o = offsets[e];
                values[o + usize::from(flipped)] += steady[k];
                if !flipped {
                    values[o + 2] += mass[k];
                }
            }
        })?;
        if dm.comm().max_int(missing.is_some().into())? > 0 {
            return Err(PdeError::Unsupported(format!(
                "an entry of the operator between the nodes {:?}, which are not the ends of an \
                 edge (P1 elements only)",
                missing
            )));
        }
        let mut global = Vector::create_global(&edge_dm)?;
        global.set(0.0)?;
        edge_dm.local_to_global(&local, InsertMode::Add, &mut global)?;
        edge_dm.global_to_local(&global, &mut local)?;
        let ghosts = dm.ghost_points()?;
        let (mut ends, mut steady, mut mass) = (Vec::new(), Vec::new(), Vec::new());
        local.with_array(|values| {
            for (k, edge) in points.enumerate() {
                if ghosts.binary_search(&edge).is_ok() {
                    continue;
                }
                let o = offsets[k];
                ends.push(cones[k]);
                steady.push([values[o], values[o + 1]]);
                mass.push(values[o + 2]);
            }
        })?;
        Ok(Edges::from_parts(
            disc.shared().local_size,
            ends,
            steady,
            mass,
        ))
    }

    /// The edges `ends` between the `nodes` entries of local vectors with the coefficients
    /// `steady` and `mass`, and the edges of each node.
    fn from_parts(
        nodes: usize,
        ends: Vec<[usize; 2]>,
        steady: Vec<[f64; 2]>,
        mass: Vec<f64>,
    ) -> Edges {
        Edges {
            ends,
            steady,
            mass,
            node_count: nodes,
            nodes: OnceLock::new(),
        }
    }

    /// The edges of each node, made at the first call.
    fn nodes(&self) -> &NodeEdges {
        self.nodes
            .get_or_init(|| NodeEdges::new(self.node_count, &self.ends))
    }

    /// The number of edges (of this process).
    pub(crate) fn len(&self) -> usize {
        self.ends.len()
    }

    /// The upwinding of the advection on each edge, `[i, j]` and `min(d_ij, |k_ij - k_ji| / 2)`:
    /// the artificial diffusion of the advective part of the coefficients, zero for diffusion
    /// alone and where diffusion outweighs advection (see [`crate::Problem::step_to`]).
    pub(crate) fn upwinding(&self) -> impl Iterator<Item = ([usize; 2], f64)> + '_ {
        self.iter()
            .zip(&self.steady)
            .map(|(e, &[kij, kji])| (e.ends, e.diffusion.min(0.5 * (kij - kji).abs())))
    }

    /// The edges with their coefficients.
    pub(crate) fn iter(&self) -> impl Iterator<Item = Edge> + '_ {
        (self.ends.iter().zip(&self.steady).zip(&self.mass))
            .map(|((&ends, &steady), &mass)| Edge::new(ends, steady, mass))
    }

    /// The edge `e` with its coefficients.
    pub(crate) fn edge(&self, e: usize) -> Edge {
        Edge::new(self.ends[e], self.steady[e], self.mass[e])
    }

    /// Adds what the edges give their nodes, `values` (one per edge), into `out` (one entry per
    /// node): `values[e]` into `i` and `-values[e]` into `j` of each edge `e = [i, j]`, summed by
    /// each node in the order of its edges, on the threads of `parallel` in blocks of `block`
    /// nodes.
    fn gather(&self, parallel: &Parallel, block: usize, values: &[f64], out: &mut [f64]) {
        let nodes = self.nodes();
        assert!(values.len() == self.len() && out.len() == nodes.len());
        in_blocks(parallel, block, out.par_iter_mut(), |n, out| {
            for (e, side) in nodes.of(n) {
                if side == 0 {
                    *out += values[e];
                } else {
                    *out -= values[e];
                }
            }
        });
    }

    /// The largest value of `u` (one entry per node) at each node and its neighbours into `max`,
    /// and the largest of the negated values into `negated_min`, on the threads of `parallel` in
    /// blocks of `block` nodes.
    fn neighbour_bounds(
        &self,
        parallel: &Parallel,
        block: usize,
        u: &[f64],
        max: &mut [f64],
        negated_min: &mut [f64],
    ) {
        let nodes = self.nodes();
        assert!(u.len() == nodes.len() && max.len() == u.len() && negated_min.len() == u.len());
        let bounds = max.par_iter_mut().zip(negated_min.par_iter_mut());
        in_blocks(parallel, block, bounds, |n, (max, negated_min)| {
            let (mut high, mut low) = (u[n], -u[n]);
            for other in nodes.neighbours_of(n) {
                let other = u[other];
                high = high.max(other);
                low = low.max(-other);
            }
            (*max, *negated_min) = (high, low);
        });
    }
}

impl Edge {
    /// The edge between the nodes `ends` with the steady terms `[k_ij, k_ji]` and the mass term
    /// `m_ij`.
    #[inline]
    fn new(ends: [usize; 2], [kij, kji]: [f64; 2], mass: f64) -> Edge {
        let diffusion = kij.max(kji).max(0.0);
        let low = [diffusion - kij, diffusion - kji];
        Edge {
            ends,
            diffusion,
            mass,
            low,
            lambda: (low[0] + low[1]).max(2.0 * diffusion),
        }
    }
}

/// How the limited flux of an edge depends on the state near it, for the Jacobian of the
/// nonlinear solve (see [`crate::Transport::reassemble_limited`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Linearization {
    /// `f*_ij = alpha_ij f_ij` with the fraction `alpha_ij` frozen: the derivative
    /// `alpha_ij (d_ij + shift m_ij) (e_i - e_j)` (that of the Galerkin form for `alpha_ij` 1).
    Fraction(f64),
    /// `f*_ij` the room of one of its nodes: the derivative `g e_i + h e_j`, `[g, h]`.
    Room([f64; 2]),
}

/// How the antidiffusive fluxes are limited.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limiter {
    /// Monolithic convex limiting (Kuzmin 2020): each flux keeps the bar states of both its
    /// nodes within their bounds, edge by edge. The scheme of [`crate::Problem`].
    Convex,
    /// Zalesak's flux-corrected transport with the same bounds: the positive and the negative
    /// fluxes into a node are scaled together so that their sums keep the node within the sum of
    /// the room of its edges (for comparison, see `docs/methods/transport.md`).
    Fct,
}

/// The limited antidiffusive fluxes of the edges of a discretization at a state (see the module
/// documentation), with the bounds of each node from its neighbours on every process, and how
/// they depend on the state, for the Jacobian.
#[derive(Debug)]
pub(crate) struct Correction {
    edges: Arc<Edges>,
    limiter: Limiter,
    /// The threads of the process.
    parallel: Parallel,
    /// The DM of the level without essential boundaries: its local vectors are those of the
    /// problem, and its global vectors hold every node, for the bounds.
    dm: Dm,
    /// Whether each entry of local vectors is a Dirichlet node, whose equation the scheme does
    /// not solve: its bounds limit no flux.
    essential: Vec<bool>,
    /// Each limited flux of the last evaluation, and how it depends on the state near it.
    limited: Vec<f64>,
    linearization: Vec<Linearization>,
    /// The bounds of the nodes of the step, `[max, min]` by entry of local vectors (see
    /// [`Correction::start_step`]), and those of the step before, which the balance at its end
    /// takes.
    start: [Vec<f64>; 2],
    before: [Vec<f64>; 2],
    /// The solution at the start of the step before, for the prediction of the next.
    previous: Option<Vec<f64>>,
    work: Work,
}

#[derive(Debug)]
struct Work {
    /// Local vectors: the bounds of the nodes, largest and smallest, then for the limiter of
    /// Zalesak the sums of the fluxes and of the room of a node.
    max: Vector,
    min: Vector,
    sums: [Vector; 2],
    /// A global vector of the DM.
    global: Vector,
    /// For the limiter of Zalesak, kept from one evaluation to the next: the room of the nodes
    /// of each edge ([`Rooms::of`]), and the sums of each node `[P+, P-, Q+, Q-]` (entries of
    /// local vectors).
    rooms: Vec<[[f64; 2]; 2]>,
    zalesak: [Vec<f64>; 4],
}

impl Correction {
    /// The fluxes of `edges` (of a discretization whose level without essential boundaries is
    /// `free`), limited by `limiter`, with the Dirichlet nodes `essential` (by entry of local
    /// vectors), computed on the threads of `parallel`.
    pub(crate) fn new(
        edges: Arc<Edges>,
        free: &Discretization,
        essential: Vec<bool>,
        limiter: Limiter,
        parallel: &Parallel,
    ) -> Result<Correction> {
        let local = || free.local_vector();
        Ok(Correction {
            parallel: parallel.clone(),
            limited: vec![0.0; edges.len()],
            linearization: vec![Linearization::Fraction(1.0); edges.len()],
            start: [Vec::new(), Vec::new()],
            before: [Vec::new(), Vec::new()],
            previous: None,
            edges,
            limiter,
            dm: free.dm().clone(),
            essential,
            work: Work {
                max: local()?,
                min: local()?,
                sums: [local()?, local()?],
                global: free.global_vector()?,
                rooms: Vec::new(),
                zalesak: Default::default(),
            },
        })
    }

    /// The limiter.
    pub(crate) fn limiter(&self) -> Limiter {
        self.limiter
    }

    /// Sets the limiter.
    pub(crate) fn set_limiter(&mut self, limiter: Limiter) {
        self.limiter = limiter;
    }

    /// The edges.
    pub(crate) fn edges(&self) -> &Arc<Edges> {
        &self.edges
    }

    /// How the limited fluxes of the last call of [`Correction::fluxes`] depend on the state
    /// near them, by edge, for the Jacobian.
    pub(crate) fn linearization(&self) -> &[Linearization] {
        &self.linearization
    }

    /// Takes the bounds of the nodes for a step from `u` (a local vector, with the Dirichlet
    /// values), the solution at its start: the smallest and largest value of each node and its
    /// neighbours, in `u` and in the prediction `2 u - u_before` from the solution at the start
    /// of the step before (none after `restart`), limited to the range of the values of `u`. They
    /// stay fixed over the step, so that the limited fluxes depend on the state through their
    /// own edge only. Collective.
    pub(crate) fn start_step(&mut self, u: &Vector, restart: bool) -> Result<()> {
        let u = u.with_array(<[f64]>::to_vec)?;
        let [mut max, mut min] = self.bounds(&u)?;
        if let (false, Some(previous)) = (restart, &self.previous) {
            let comm = self.dm.comm();
            let highest = comm.max_real(u.iter().copied().fold(f64::NEG_INFINITY, f64::max))?;
            let lowest = -comm.max_real(-u.iter().copied().fold(f64::INFINITY, f64::min))?;
            let predicted: Vec<f64> = (u.iter().zip(previous))
                .map(|(u, p)| (2.0 * u - p).clamp(lowest, highest))
                .collect();
            let [p_max, p_min] = self.bounds(&predicted)?;
            for (m, p) in max.iter_mut().zip(p_max) {
                *m = m.max(p);
            }
            for (m, p) in min.iter_mut().zip(p_min) {
                *m = m.min(p);
            }
        }
        self.before = std::mem::replace(&mut self.start, [max, min]);
        self.previous = Some(u);
        Ok(())
    }

    /// Takes the bounds of the next step afresh from `u`, as [`Correction::start_step`] after a
    /// restart, where a step ended at `u` and set them already: the bounds of the step which
    /// ended stay those of the balance at its end. Collective.
    pub(crate) fn start_afresh(&mut self, u: &Vector) -> Result<()> {
        let before = std::mem::take(&mut self.before);
        self.start_step(u, true)?;
        self.before = before;
        Ok(())
    }

    /// Adds the limited fluxes at the state `u` (a local vector, with the Dirichlet values) with
    /// the time derivative `u_t` (a local vector, zero at the Dirichlet nodes) into `out` (the
    /// entries of a local vector, this process's share of a global vector, which
    /// `local_to_global` with [`InsertMode::Add`] sums): `f*_ij` into `i`, `-f*_ij` into `j`.
    /// The bounds are those of the step ([`Correction::start_step`]), or with `step_before`
    /// those of the step before, which ended at `u`.
    pub(crate) fn fluxes(
        &mut self,
        u: &Vector,
        u_t: &Vector,
        step_before: bool,
        out: &mut [f64],
    ) -> Result<()> {
        // The arrays in place: this runs at every residual of the nonlinear solves.
        u.with_array(|u| u_t.with_array(|u_t| self.fluxes_of(u, u_t, step_before, out)))???;
        Ok(())
    }

    /// [`Correction::fluxes`] of the entries `u` and `u_t` of the local vectors.
    fn fluxes_of(
        &mut self,
        u: &[f64],
        u_t: &[f64],
        step_before: bool,
        out: &mut [f64],
    ) -> Result<()> {
        let [max, min] = if step_before {
            &self.before
        } else {
            &self.start
        };
        let rooms_at = Rooms {
            u,
            u_t,
            max,
            min,
            essential: &self.essential,
        };
        let (parallel, block, edges) = (&self.parallel, AFC_BLOCK, &*self.edges);
        match self.limiter {
            Limiter::Convex => {
                convex(
                    parallel,
                    block,
                    edges,
                    &rooms_at,
                    &mut self.limited,
                    &mut self.linearization,
                );
                edges.gather(parallel, block, &self.limited, out);
            }
            Limiter::Fct => {
                // The raw flux of each edge and the room of its nodes, and the sums of the
                // positive and negative fluxes into each node and of its room.
                let Work { rooms, zalesak, .. } = &mut self.work;
                rooms.resize(edges.len(), [[0.0; 2]; 2]);
                raw(parallel, block, edges, &rooms_at, &mut self.limited, rooms);
                for sums in zalesak.iter_mut() {
                    sums.resize(u.len(), 0.0);
                }
                zalesak_sums(parallel, block, edges, &self.limited, rooms, zalesak);
                // The ratios R+ and R- of the nodes, from the sums of every process.
                let [p_plus, p_minus, q_plus, q_minus] = std::mem::take(zalesak);
                let r_plus = self.ratios(&p_plus, &q_plus);
                let r_minus = self.ratios(&p_minus, &q_minus);
                self.work.zalesak = [p_plus, p_minus, q_plus, q_minus];
                let (r_plus, r_minus) = (r_plus?, r_minus?);
                let (parallel, edges) = (&self.parallel, &*self.edges);
                fct(
                    parallel,
                    block,
                    edges,
                    &self.essential,
                    [&r_plus, &r_minus],
                    &mut self.limited,
                    &mut self.linearization,
                );
                edges.gather(parallel, block, &self.limited, out);
            }
        }
        Ok(())
    }

    /// Zalesak's ratios of the nodes, `Q / P` where `P` exceeds `Q` in size, else 1, from this
    /// process's shares `p` and `q` of the sums of the fluxes and of the room (entries of local
    /// vectors), summed over the processes. Collective.
    fn ratios(&mut self, p: &[f64], q: &[f64]) -> Result<Vec<f64>> {
        let Work { sums, global, .. } = &mut self.work;
        let [p_local, q_local] = sums;
        let sum = |values: &[f64], local: &mut Vector| -> Result<Vector> {
            local.with_array_mut(|l| l.copy_from_slice(values))?;
            let mut summed = global.duplicate()?;
            summed.set(0.0)?;
            self.dm
                .local_to_global(&*local, InsertMode::Add, &mut summed)?;
            Ok(summed)
        };
        let mut p_global = sum(p, p_local)?;
        let q_global = sum(q, q_local)?;
        p_global.with_array_mut(|p| {
            q_global.with_array(|q| {
                for (p, q) in p.iter_mut().zip(q) {
                    *p = if p.abs() > q.abs() { q / *p } else { 1.0 };
                }
            })
        })??;
        self.dm.global_to_local(&p_global, p_local)?;
        Ok(p_local.with_array(<[f64]>::to_vec)?)
    }

    /// The bounds of every node from the state `u` (the entries of a local vector): the largest
    /// and smallest value of it and its neighbours, on the edges of every process, `[max, min]`
    /// by entry of local vectors. Collective.
    fn bounds(&mut self, u: &[f64]) -> Result<[Vec<f64>; 2]> {
        let Work {
            max, min, global, ..
        } = &mut self.work;
        let (parallel, block, edges) = (&self.parallel, AFC_BLOCK, &*self.edges);
        // The smallest as the largest of the negated values.
        max.with_array_mut(|max| {
            min.with_array_mut(|min| edges.neighbour_bounds(parallel, block, u, max, min))
        })??;
        for bound in [&mut *max, &mut *min] {
            self.dm.local_to_global_max(&*bound, global)?;
            self.dm.global_to_local(global, bound)?;
        }
        let max = max.with_array(<[f64]>::to_vec)?;
        let min = min.with_array(|min| min.iter().map(|m| -m).collect())?;
        Ok([max, min])
    }
}

/// The limited flux of the edge `e` with the raw flux `f` and the room `[ri, rj]` of its nodes
/// (see [`Rooms::of`]), and how it depends on the state near it.
fn limit(e: &Edge, f: f64, [ri, rj]: [[f64; 2]; 2]) -> (f64, Linearization) {
    // Into i, out of j; or out of i, into j.
    let bound = if f > 0.0 {
        ri[0].min(-rj[1])
    } else {
        ri[1].max(-rj[0])
    };
    let limited = if f > 0.0 { f.min(bound) } else { f.max(bound) };
    // The derivative of a flux at the room of a node, `lambda (bound - ubar)`
    // with the bound fixed: that of the bar state. A flux equal to its bound
    // takes the derivative of the bound, the limited side: at a state constant
    // around an edge whose nodes have the bounds of that state (a field of zero
    // ahead of a front, a plateau), the raw flux and the rooms are zero, and so
    // is the limited flux at every state near it. The derivative of the raw flux
    // there made the first Newton iteration of a step solve the Galerkin form
    // where the scheme is the low-order one.
    let ([l_ij, l_ji], lambda) = (e.low, e.lambda);
    let linear = if limited == f && f != bound {
        Linearization::Fraction(1.0)
    } else if limited == 0.0 {
        Linearization::Room([0.0; 2])
    } else if limited == ri[0] || limited == ri[1] {
        // lambda (bound_i - ubar_ij)
        //   = lambda bound_i - (lambda - l_ij) u_i - l_ij u_j.
        Linearization::Room([l_ij - lambda, -l_ij])
    } else {
        // lambda (ubar_ji - bound_j)
        //   = l_ji u_i + (lambda - l_ji) u_j - lambda bound_j.
        Linearization::Room([l_ji, lambda - l_ji])
    };
    (limited, linear)
}

/// Runs `f(index, entry)` for each entry of `entries`, one per edge or one per node (of one array,
/// or of several zipped), on the threads of `parallel` in blocks of `block` entries: block `b`
/// is the entries `b block..(b + 1) block`, run by one thread in their order.
fn in_blocks<I>(parallel: &Parallel, block: usize, entries: I, f: impl Fn(usize, I::Item) + Sync)
where
    I: IndexedParallelIterator,
{
    parallel.run(|| {
        entries
            .enumerate()
            .fold_chunks(block, || (), |(), (index, entry)| f(index, entry))
            .for_each(drop);
    });
}

/// The limited flux of each edge of `edges` at `rooms` (the convex limiter, [`limit`]) into
/// `limited`, and how it depends on the state into `linear`, one per edge, on the threads of
/// `parallel` in blocks of `block` edges.
fn convex(
    parallel: &Parallel,
    block: usize,
    edges: &Edges,
    rooms: &Rooms<'_>,
    limited: &mut [f64],
    linear: &mut [Linearization],
) {
    assert!(limited.len() == edges.len() && linear.len() == edges.len());
    let entries = limited.par_iter_mut().zip(linear.par_iter_mut());
    in_blocks(parallel, block, entries, |e, (limited, linear)| {
        let e = edges.edge(e);
        let (f, room) = rooms.of(&e);
        (*limited, *linear) = limit(&e, f, room);
    });
}

/// The raw flux of each edge of `edges` and the room of its nodes at `rooms` ([`Rooms::of`])
/// into `fluxes` and `room`, one per edge, on the threads of `parallel` in blocks of `block`
/// edges.
fn raw(
    parallel: &Parallel,
    block: usize,
    edges: &Edges,
    rooms: &Rooms<'_>,
    fluxes: &mut [f64],
    room: &mut [[[f64; 2]; 2]],
) {
    assert!(fluxes.len() == edges.len() && room.len() == edges.len());
    let entries = fluxes.par_iter_mut().zip(room.par_iter_mut());
    in_blocks(parallel, block, entries, |e, (flux, room)| {
        (*flux, *room) = rooms.of(&edges.edge(e));
    });
}

/// Zalesak's sums of each node of `edges` (one entry per node), `[P+, P-, Q+, Q-]`: of the
/// positive and the negative raw fluxes `fluxes` into it and of the room `room` of its edges
/// into it and out of it, by each node in the order of its edges, on the threads of `parallel`
/// in blocks of `block` nodes.
fn zalesak_sums(
    parallel: &Parallel,
    block: usize,
    edges: &Edges,
    fluxes: &[f64],
    room: &[[[f64; 2]; 2]],
    sums: &mut [Vec<f64>; 4],
) {
    let nodes = edges.nodes();
    assert!(fluxes.len() == edges.len() && room.len() == edges.len());
    assert!(sums.iter().all(|s| s.len() == nodes.len()));
    let [p_plus, p_minus, q_plus, q_minus] = sums;
    let entries = (
        p_plus.par_iter_mut(),
        p_minus.par_iter_mut(),
        q_plus.par_iter_mut(),
        q_minus.par_iter_mut(),
    )
        .into_par_iter();
    in_blocks(
        parallel,
        block,
        entries,
        |n, (p_plus, p_minus, q_plus, q_minus)| {
            let mut sum = [0.0; 4];
            for (e, side) in nodes.of(n) {
                let sign = if side == 0 { 1.0 } else { -1.0 };
                let g: f64 = sign * fluxes[e];
                sum[0] += g.max(0.0);
                sum[1] += g.min(0.0);
                sum[2] += room[e][side][0];
                sum[3] += room[e][side][1];
            }
            [*p_plus, *p_minus, *q_plus, *q_minus] = sum;
        },
    );
}

/// Zalesak's limiter of the raw fluxes `fluxes` of `edges` with the ratios `[R+, R-]` of the nodes
/// (1 at the Dirichlet nodes `essential`), in place, and their linearization into `linear` (none:
/// the low-order Jacobian, a defect correction), on the threads of `parallel` in blocks of
/// `block` edges.
fn fct(
    parallel: &Parallel,
    block: usize,
    edges: &Edges,
    essential: &[bool],
    [r_plus, r_minus]: [&[f64]; 2],
    fluxes: &mut [f64],
    linear: &mut [Linearization],
) {
    assert!(fluxes.len() == edges.len() && linear.len() == edges.len());
    let ratio = |n: usize, r: &[f64]| if essential[n] { 1.0 } else { r[n] };
    let entries = fluxes.par_iter_mut().zip(linear.par_iter_mut());
    in_blocks(parallel, block, entries, |e, (flux, linear)| {
        let [i, j] = edges.ends[e];
        let f = *flux;
        let alpha = if f > 0.0 {
            ratio(i, r_plus).min(ratio(j, r_minus))
        } else if f < 0.0 {
            ratio(i, r_minus).min(ratio(j, r_plus))
        } else {
            1.0
        };
        *linear = Linearization::Fraction(0.0);
        *flux = alpha * f;
    });
}

/// The state of the nodes, for the raw flux of an edge and the room of its nodes.
struct Rooms<'a> {
    u: &'a [f64],
    u_t: &'a [f64],
    max: &'a [f64],
    min: &'a [f64],
    essential: &'a [bool],
}

impl Rooms<'_> {
    /// The raw flux `f_ij` of the edge `e`, and the room of its nodes `[i, j]`: the largest flux
    /// into the node (positive) and out of it (negative) which keeps its bar state within its
    /// bounds; unlimited at a Dirichlet node, none on an edge without low-order coupling.
    fn of(&self, e: &Edge) -> (f64, [[f64; 2]; 2]) {
        let Rooms {
            u,
            u_t,
            max,
            min,
            essential,
        } = *self;
        let [i, j] = e.ends;
        let f = e.mass * (u_t[i] - u_t[j]) + e.diffusion * (u[i] - u[j]);
        let lambda = e.lambda;
        if lambda <= 0.0 {
            return (f, [[0.0; 2]; 2]);
        }
        let bar = [
            u[i] + e.low[0] / lambda * (u[j] - u[i]),
            u[j] + e.low[1] / lambda * (u[i] - u[j]),
        ];
        let room = |k: usize, n: usize| {
            if essential[n] {
                [f64::INFINITY, f64::NEG_INFINITY]
            } else {
                [
                    (lambda * (max[n] - bar[k])).max(0.0),
                    (lambda * (min[n] - bar[k])).min(0.0),
                ]
            }
        };
        (f, [room(0, i), room(1, j)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An edge of advection from `i` to `j` (`k_ij = 1/2`, `k_ji = -1/2`, so `d_ij = 1/2`,
    /// `l_ij = 0`, `l_ji = 1`, `lambda_ij = 1`), without mass.
    fn edge() -> Edge {
        Edge {
            ends: [0, 1],
            diffusion: 0.5,
            mass: 0.0,
            low: [0.0, 1.0],
            lambda: 1.0,
        }
    }

    /// The limited flux of `edge()` at the state `u` with the bounds `[min, max]` of both nodes.
    fn limited(u: [f64; 2], bounds: [f64; 2]) -> (f64, Linearization) {
        let e = edge();
        let rooms = Rooms {
            u: &u,
            u_t: &[0.0; 2],
            max: &[bounds[1]; 2],
            min: &[bounds[0]; 2],
            essential: &[false; 2],
        };
        let (f, room) = rooms.of(&e);
        limit(&e, f, room)
    }

    /// The derivative `[d/du_i, d/du_j]` of the limited flux of a linearization (shift 0).
    fn derivative(linear: Linearization) -> [f64; 2] {
        match linear {
            Linearization::Fraction(alpha) => [alpha * 0.5, -alpha * 0.5],
            Linearization::Room(gh) => gh,
        }
    }

    /// One-sided differences of the limited flux at `u` in each direction of each node.
    fn differences(u: [f64; 2], bounds: [f64; 2]) -> Vec<[f64; 2]> {
        let h = 1e-7;
        let at = limited(u, bounds).0;
        [h, -h]
            .iter()
            .map(|&h| {
                let mut d = [0.0; 2];
                for (k, d) in d.iter_mut().enumerate() {
                    let mut v = u;
                    v[k] += h;
                    *d = (limited(v, bounds).0 - at) / h;
                }
                d
            })
            .collect()
    }

    /// A random number in `[0, 1)` from the state `x` (xorshift), the same on every platform.
    fn random(x: &mut u64) -> f64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        (*x >> 11) as f64 / (1u64 << 53) as f64
    }

    /// The edges of a triangulated square grid of `side` by `side` nodes (the sides of its
    /// squares and one diagonal of each, as a mesh of P1 elements has them), with the
    /// coefficients of advection and diffusion (`k_ij + k_ji = -2 d`, a divergence free
    /// velocity) and of the mass term at random, in a random order of the edges, as a mesh
    /// numbers them; the state, its time derivative and a fifth of the nodes Dirichlet nodes at
    /// random.
    struct Grid {
        edges: Edges,
        u: Vec<f64>,
        u_t: Vec<f64>,
        essential: Vec<bool>,
    }

    fn grid(side: usize) -> Grid {
        let mut x = 0x9e37_79b9_7f4a_7c15;
        let mut ends = Vec::new();
        for r in 0..side {
            for c in 0..side {
                let n = r * side + c;
                if c + 1 < side {
                    ends.push([n, n + 1]);
                }
                if r + 1 < side {
                    ends.push([n + side, n]);
                }
                if c + 1 < side && r + 1 < side {
                    ends.push([n, n + side + 1]);
                }
            }
        }
        for k in (1..ends.len()).rev() {
            ends.swap(k, (random(&mut x) * (k + 1) as f64) as usize);
        }
        let steady = (0..ends.len())
            .map(|_| {
                let (d, a) = (random(&mut x), 4.0 * random(&mut x) - 2.0);
                [-d + a, -d - a]
            })
            .collect();
        let mass = (0..ends.len()).map(|_| random(&mut x) / 12.0).collect();
        let nodes = side * side;
        Grid {
            edges: Edges::from_parts(nodes, ends, steady, mass),
            u: (0..nodes).map(|_| random(&mut x)).collect(),
            u_t: (0..nodes).map(|_| random(&mut x) - 0.5).collect(),
            essential: (0..nodes).map(|_| random(&mut x) < 0.2).collect(),
        }
    }

    /// What the threads compute of the fluxes of `grid` in blocks of `block`: the bounds of the
    /// nodes from their neighbours (`[max, negated min]`), the convex limiter's limited fluxes
    /// (by edge) and their linearizations, the limited fluxes gathered by the nodes, the raw
    /// fluxes and rooms (by edge), Zalesak's sums of the nodes, and the fluxes Zalesak's limiter
    /// limits with them (by edge) and gathered by the nodes.
    struct Computed {
        bounds: [Vec<f64>; 2],
        limited: Vec<f64>,
        linear: Vec<Linearization>,
        gathered: Vec<f64>,
        raw: Vec<f64>,
        room: Vec<[[f64; 2]; 2]>,
        sums: [Vec<f64>; 4],
        fct: Vec<f64>,
        fct_gathered: Vec<f64>,
    }

    fn compute(parallel: &Parallel, block: usize, grid: &Grid) -> Computed {
        let Grid {
            edges,
            u,
            u_t,
            essential,
        } = grid;
        let (m, n) = (edges.len(), u.len());
        let mut bounds = [vec![0.0; n], vec![0.0; n]];
        let [max, negated_min] = &mut bounds;
        edges.neighbour_bounds(parallel, block, u, max, negated_min);
        let min: Vec<f64> = negated_min.iter().map(|m| -m).collect();
        let rooms = Rooms {
            u,
            u_t,
            max,
            min: &min,
            essential,
        };
        let mut limited = vec![0.0; m];
        let mut linear = vec![Linearization::Fraction(1.0); m];
        convex(parallel, block, edges, &rooms, &mut limited, &mut linear);
        let mut gathered = vec![0.0; n];
        edges.gather(parallel, block, &limited, &mut gathered);
        let (mut raw_fluxes, mut room) = (vec![0.0; m], vec![[[0.0; 2]; 2]; m]);
        raw(parallel, block, edges, &rooms, &mut raw_fluxes, &mut room);
        let mut sums: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; n]);
        zalesak_sums(parallel, block, edges, &raw_fluxes, &room, &mut sums);
        // The ratios of one process ([`Correction::ratios`] without the sum over processes).
        let ratio = |p: &[f64], q: &[f64]| -> Vec<f64> {
            (p.iter().zip(q))
                .map(|(p, q)| if p.abs() > q.abs() { q / p } else { 1.0 })
                .collect()
        };
        let [r_plus, r_minus] = [ratio(&sums[0], &sums[2]), ratio(&sums[1], &sums[3])];
        let mut fct_fluxes = raw_fluxes.clone();
        let mut fct_linear = vec![Linearization::Fraction(1.0); m];
        let ratios = [&r_plus[..], &r_minus[..]];
        fct(
            parallel,
            block,
            edges,
            essential,
            ratios,
            &mut fct_fluxes,
            &mut fct_linear,
        );
        assert!(
            fct_linear
                .iter()
                .all(|l| *l == Linearization::Fraction(0.0))
        );
        let mut fct_gathered = vec![0.0; n];
        edges.gather(parallel, block, &fct_fluxes, &mut fct_gathered);
        // The grid limits some fluxes, others not, with either limiter.
        let limits = |l: &&Linearization| matches!(l, Linearization::Room(_));
        let limited_edges = linear.iter().filter(limits).count();
        assert!(
            limited_edges > m / 10 && limited_edges < m - m / 10,
            "{limited_edges} of {m}"
        );
        let scaled = (fct_fluxes.iter().zip(&raw_fluxes))
            .filter(|(f, r)| f != r)
            .count();
        assert!(scaled > m / 10 && scaled < m - m / 10, "{scaled} of {m}");
        Computed {
            bounds,
            limited,
            linear,
            gathered,
            raw: raw_fluxes,
            room,
            sums,
            fct: fct_fluxes,
            fct_gathered,
        }
    }

    /// The bytes of `computed`, every value bit for bit.
    fn bytes(computed: &Computed) -> Vec<u8> {
        let mut values = Vec::new();
        values.extend(computed.bounds.iter().flatten());
        values.extend(&computed.limited);
        for linear in &computed.linear {
            match *linear {
                Linearization::Fraction(alpha) => values.extend([0.0, alpha, 0.0]),
                Linearization::Room([g, h]) => values.extend([1.0, g, h]),
            }
        }
        values.extend(&computed.gathered);
        values.extend(&computed.raw);
        values.extend(computed.room.iter().flatten().flatten());
        values.extend(computed.sums.iter().flatten());
        values.extend(&computed.fct);
        values.extend(&computed.fct_gathered);
        values.iter().flat_map(|v: &f64| v.to_le_bytes()).collect()
    }

    /// The limiters' sums and the limited fluxes of a grid of 6,400 nodes and 18,881 edges (19
    /// blocks of edges, 7 of nodes), convex and Zalesak's, on 1, 2, 3 and 4 threads: the same,
    /// as bytes.
    #[test]
    fn afc_bitwise_across_threads() {
        let grid = grid(80);
        assert!(grid.edges.len() > 4 * AFC_BLOCK && grid.u.len() > 2 * AFC_BLOCK);
        let Some(runs) = test_support::on_threads(
            1,
            &[1, 2, 3, 4],
            "afc::tests::afc_bitwise_across_threads",
            || {
                let parallel = Parallel::new(test_support::threads()).unwrap();
                assert_eq!(parallel.threads(), test_support::threads());
                Some(bytes(&compute(&parallel, AFC_BLOCK, &grid)))
            },
        ) else {
            return;
        };
        for (k, run) in runs.iter().enumerate().skip(1) {
            assert!(*run == runs[0], "{} threads against 1", k + 1);
        }
    }

    /// The same in blocks of 7 edges and nodes as in blocks of [`AFC_BLOCK`].
    #[test]
    fn afc_independent_of_block_size() {
        let grid = grid(80);
        let parallel = Parallel::new(test_support::threads()).unwrap();
        let default = compute(&parallel, AFC_BLOCK, &grid);
        let blocks_of_7 = bytes(&compute(&parallel, 7, &grid));
        assert!(
            blocks_of_7 == bytes(&default),
            "blocks of 7 against {AFC_BLOCK}"
        );
    }

    /// The gathers of the nodes against a loop over the edges which adds into both nodes of
    /// each edge (the scheme before the threads, here only), the limited fluxes of both limiters
    /// and Zalesak's sums: the same, bit for bit (each node sums its edges in the order of the
    /// loop, see the module documentation). The limiters themselves are those of the reference:
    /// both take [`limit`], [`Rooms::of`] and [`fct`].
    #[test]
    fn afc_gather_equals_scatter() {
        let grid = grid(80);
        let parallel = Parallel::new(test_support::threads()).unwrap();
        let computed = compute(&parallel, AFC_BLOCK, &grid);
        let n = grid.u.len();
        // The reference: the scatter, as the loop over the edges did it.
        let (mut fluxes, mut fct_fluxes) = (vec![0.0; n], vec![0.0; n]);
        let mut sums = [vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        for (e, edge) in grid.edges.iter().enumerate() {
            let [i, j] = edge.ends;
            for (out, f) in [
                (&mut fluxes, computed.limited[e]),
                (&mut fct_fluxes, computed.fct[e]),
            ] {
                out[i] += f;
                out[j] -= f;
            }
            for (k, (node, sign)) in [(i, 1.0), (j, -1.0)].into_iter().enumerate() {
                let g: f64 = sign * computed.raw[e];
                let room = computed.room[e][k];
                sums[0][node] += g.max(0.0);
                sums[1][node] += g.min(0.0);
                sums[2][node] += room[0];
                sums[3][node] += room[1];
            }
        }
        let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert!(
            bits(&computed.gathered) == bits(&fluxes),
            "the convex fluxes"
        );
        assert!(
            bits(&computed.fct_gathered) == bits(&fct_fluxes),
            "Zalesak's fluxes"
        );
        for (k, (a, b)) in computed.sums.iter().zip(&sums).enumerate() {
            assert!(bits(a) == bits(b), "sum {k} of [P+, P-, Q+, Q-]");
        }
    }

    /// At a state of zero whose bounds are zero (a field of zero ahead of a front) the raw flux
    /// and the rooms are zero, and the limited flux is zero for every state near it: its
    /// derivative is zero, as the one-sided differences in every direction are, not that of the
    /// raw flux (the Galerkin form, `[1/2, -1/2]`), which the tie took before.
    #[test]
    fn tie_at_empty_room_takes_the_derivative_of_the_bound() {
        let (flux, linear) = limited([0.0; 2], [0.0; 2]);
        assert_eq!(flux, 0.0);
        assert_eq!(derivative(linear), [0.0; 2]);
        for d in differences([0.0; 2], [0.0; 2]) {
            assert_eq!(d, [0.0; 2]);
        }
    }

    /// With room on both sides (bounds `[-1, 1]`) the flux of a state of zero is not limited:
    /// the derivative of the raw flux, which the differences agree with.
    #[test]
    fn flux_within_its_room_takes_the_derivative_of_the_raw_flux() {
        let (_, linear) = limited([0.0; 2], [-1.0, 1.0]);
        let expected = derivative(linear);
        assert_eq!(expected, [0.5, -0.5]);
        for d in differences([0.0; 2], [-1.0, 1.0]) {
            for (d, e) in d.iter().zip(expected) {
                assert!((d - e).abs() < 1e-9, "{d} against {e}");
            }
        }
    }
}
