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

use std::collections::HashMap;
use std::rc::Rc;

use petsc::{Dm, InsertMode, Vector};

use crate::{Discretization, PdeError, Result};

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
        let mut edges = Edges {
            ends: Vec::new(),
            steady: Vec::new(),
            mass: Vec::new(),
        };
        local.with_array(|values| {
            for (k, edge) in points.enumerate() {
                if ghosts.binary_search(&edge).is_ok() {
                    continue;
                }
                let o = offsets[k];
                edges.ends.push(cones[k]);
                edges.steady.push([values[o], values[o + 1]]);
                edges.mass.push(values[o + 2]);
            }
        })?;
        Ok(edges)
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
        (self.ends.iter().zip(&self.steady).zip(&self.mass)).map(|((&ends, &[kij, kji]), &mass)| {
            let diffusion = kij.max(kji).max(0.0);
            let low = [diffusion - kij, diffusion - kji];
            Edge {
                ends,
                diffusion,
                mass,
                low,
                lambda: (low[0] + low[1]).max(2.0 * diffusion),
            }
        })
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
    edges: Rc<Edges>,
    limiter: Limiter,
    /// The DM of the level without essential boundaries: its local vectors are those of the
    /// problem, and its global vectors hold every node, for the bounds.
    dm: Dm,
    /// Whether each entry of local vectors is a Dirichlet node, whose equation the scheme does
    /// not solve: its bounds limit no flux.
    essential: Vec<bool>,
    /// How each limited flux of the last evaluation depends on the state near it.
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
}

impl Correction {
    /// The fluxes of `edges` (of a discretization whose level without essential boundaries is
    /// `free`), limited by `limiter`, with the Dirichlet nodes `essential` (by entry of local
    /// vectors).
    pub(crate) fn new(
        edges: Rc<Edges>,
        free: &Discretization,
        essential: Vec<bool>,
        limiter: Limiter,
    ) -> Result<Correction> {
        let local = || free.local_vector();
        Ok(Correction {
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
    pub(crate) fn edges(&self) -> &Rc<Edges> {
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
        let rooms = Rooms {
            u,
            u_t,
            max,
            min,
            essential: &self.essential,
        };
        match self.limiter {
            Limiter::Convex => {
                for (e, linear) in self.edges.iter().zip(self.linearization.iter_mut()) {
                    let (f, rooms) = rooms.of(&e);
                    let [i, j] = e.ends;
                    let (limited, linearization) = limit(&e, f, rooms);
                    *linear = linearization;
                    out[i] += limited;
                    out[j] -= limited;
                }
            }
            Limiter::Fct => {
                let n = u.len();
                // The sums of the positive and negative fluxes into each node, and of its room.
                let mut sums = [vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]];
                let mut fluxes = Vec::with_capacity(self.edges.len());
                for e in self.edges.iter() {
                    let (f, room) = rooms.of(&e);
                    for (k, (node, sign)) in [(e.ends[0], 1.0), (e.ends[1], -1.0)]
                        .into_iter()
                        .enumerate()
                    {
                        let g: f64 = sign * f;
                        sums[0][node] += g.max(0.0);
                        sums[1][node] += g.min(0.0);
                        sums[2][node] += room[k][0];
                        sums[3][node] += room[k][1];
                    }
                    fluxes.push(f);
                }
                let [p_plus, p_minus, q_plus, q_minus] = sums;
                // The ratios R+ and R- of the nodes, from the sums of every process.
                let r_plus = self.ratios(&p_plus, &q_plus)?;
                let r_minus = self.ratios(&p_minus, &q_minus)?;
                let ratio = |n: usize, r: &[f64]| if self.essential[n] { 1.0 } else { r[n] };
                let edges = self.edges.iter().zip(fluxes);
                for ((e, f), linear) in edges.zip(self.linearization.iter_mut()) {
                    let [i, j] = e.ends;
                    let alpha = if f > 0.0 {
                        ratio(i, &r_plus).min(ratio(j, &r_minus))
                    } else if f < 0.0 {
                        ratio(i, &r_minus).min(ratio(j, &r_plus))
                    } else {
                        1.0
                    };
                    // No derivative: the low-order Jacobian, a defect correction.
                    *linear = Linearization::Fraction(0.0);
                    out[i] += alpha * f;
                    out[j] -= alpha * f;
                }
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
        max.with_array_mut(|max| {
            min.with_array_mut(|min| {
                max.copy_from_slice(u);
                // The smallest as the largest of the negated values.
                for (min, u) in min.iter_mut().zip(u) {
                    *min = -u;
                }
                for e in self.edges.iter() {
                    let [i, j] = e.ends;
                    max[i] = max[i].max(u[j]);
                    max[j] = max[j].max(u[i]);
                    min[i] = min[i].max(-u[j]);
                    min[j] = min[j].max(-u[i]);
                }
            })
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
