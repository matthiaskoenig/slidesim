//! The multirate transport on the CPU, in double precision: Heun's method over the cells and
//! faces of each level of a [`TransportPlan`] ([`Group`]), every face's flux computed once per
//! stage and gathered by both its cells.
//!
//! A base step runs over the `2^max` substeps of the finest level. A level `l` steps by `dt /
//! 2^l` over each of its intervals: the first stage's fluxes at the interval's start, the rest
//! at its end, after the finer levels' steps within it. The cells of level `l` take a Heun step
//! with their faces of level `l` and the register of their faces of level `l + 1` (the time
//! integral of those faces' fluxes over the interval, which the finer level's steps applied to
//! its own cells and registered here); the cells of level `l - 1` beside them register the
//! level's fluxes in turn. Within its interval a cell is read by the finer levels linearly in
//! time between its value and its prediction for the interval's end ([`read`]), which keeps the
//! scheme second order in time across the levels. Each stage computes the flux of
//! every face of the level into an array (the faces in blocks on the threads of the rayon
//! pool), then each cell of the group sums the fluxes of its faces in the order of its
//! compressed row: no cell is written by two threads and no sum depends on the threads, so a
//! step gives the same bits on any number of them. With a single level the group is the whole
//! plan, no register is used and the base step is one Heun step.

use rayon::prelude::*;

use super::levels::{Group, Levels, groups};
use super::plan::{Boundary, BoundaryFace, Face, NONE, TransportPlan};
use crate::VoxelError;
use crate::perfusion::BLOCK;
use crate::perfusion::balance::Neumaier;

/// The flux of `face` from its upwind to its downwind cell with the concentrations `u`: the
/// flow times the upwind value, reconstructed by MUSCL with the van Leer limiter where the face
/// has a far cell, plus the diffusive flux.
///
/// With `behind = u_up - u_far` and `ahead = u_down - u_up`, the van Leer limiter's face value
/// `u_up + psi(r) behind / 2` (`r = ahead / behind`, `psi(r) = (r + |r|) / (1 + |r|)`) is `u_up +
/// behind ahead / (behind + ahead)` where the two have the same sign and `u_up` elsewhere,
/// without a division by 0.
fn face_flux(face: &Face, u: &[f64]) -> f64 {
    let up = u[face.up as usize];
    let down = u[face.down as usize];
    let mut value = up;
    if face.far != NONE {
        let behind = up - u[face.far as usize];
        let ahead = down - up;
        if behind * ahead > 0.0 {
            // Between `up` and `down` exactly, which the rounding of the sum misses by an ulp
            // where `behind` dwarfs `ahead` (the value then is `down`): a front's last cells,
            // 1e-65 behind 1e-48, would take a little more than they hold and turn negative.
            value += behind * ahead / (behind + ahead);
            value = value.clamp(up.min(down), up.max(down));
        }
    }
    face.flow * value + face.diffusive * (up - down)
}

/// The flux of the boundary face `face` into its cell with the concentrations `u` and the
/// concentration `outside` beyond it: first-order upwind (the outside's where blood enters, the
/// cell's where it leaves) plus the diffusive flux.
fn boundary_flux(face: &BoundaryFace, u: &[f64], outside: f64) -> f64 {
    let inside = u[face.cell as usize];
    let carried = if face.flow > 0.0 { outside } else { inside };
    face.flow * carried + face.diffusive * (outside - inside)
}

/// The state of a transport on the CPU.
#[derive(Debug, Clone)]
pub(crate) struct Cpu {
    /// The concentration of each cell in mM, at the start of its level's current interval.
    pub(crate) u: Vec<f64>,
    /// The amount in mM um^3 each cell's faces of the level above its own moved into it since
    /// its last step (its register), which its next step adds.
    register: Vec<f64>,
    /// The concentration each cell of a level below the finest is predicted to reach at the end
    /// of its interval: a forward Euler step over the interval with the fluxes of all its faces
    /// at its start.
    predicted: Vec<f64>,
    /// The highest concentration the finer levels read for each cell over its interval, which
    /// keeps its outflow through their faces within what its step can pay ([`ceiling`]).
    ceiling: Vec<f64>,
    /// `K / S` of each cell over its faces of its own level, its boundary faces and its
    /// continuity residual, in 1/s ([`capacities`]).
    own_rate: Vec<f64>,
    /// `K / S` of each cell over its faces of the level above its own, in 1/s.
    fine_rate: Vec<f64>,
    /// The faces and cells of each level.
    groups: Vec<Group>,
    /// The concentrations of a group's cells, gathered from `u`.
    local: Vec<f64>,
    /// The registers of a group's cells, gathered from `register`.
    local_register: Vec<f64>,
    /// The predictions or their increments of a group's cells, before they are scattered.
    local_predicted: Vec<f64>,
    /// The ceilings of a group's cells, before they are scattered.
    local_ceiling: Vec<f64>,
    /// The concentrations after the first stage, and those of the group's cells of other
    /// levels at the stage's end.
    stage: Vec<f64>,
    /// The concentrations after the second stage, before they become the cells'.
    next: Vec<f64>,
    /// The registers after the step, before they become the cells'.
    next_register: Vec<f64>,
    /// The fluxes of the first stage of each level, computed at the start of its interval: the
    /// group's faces', then its boundary faces'.
    first: Vec<Vec<f64>>,
    /// The fluxes of the second stage, then the mean of the two.
    second: Vec<f64>,
    /// The amount that entered through each boundary face of each group, in mM um^3, a
    /// compensated sum over the steps (a face of a fine level adds millions of them).
    inflow: Vec<Vec<Neumaier>>,
    /// The amount that left through each boundary face of each group, in mM um^3.
    outflow: Vec<Vec<Neumaier>>,
    /// The amount the compensation of the continuity residual added, in mM um^3.
    continuity: Neumaier,
}

/// Which end of an interval a read of a cell of a coarser level comes from: at the start of a
/// finer level's interval the coarser levels whose interval ended there have stepped; at its end
/// those whose interval ends there have not yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Start,
    End,
}

impl Cpu {
    /// The state of `plan` at its initial concentration.
    ///
    /// Errors: [`VoxelError::Capacity`] where the plan's faces and its well links pass a 32-bit
    /// index (the CPU indexes its well links as faces).
    pub(crate) fn new(plan: &TransportPlan) -> Result<Cpu, VoxelError> {
        let groups = groups(plan, &plan.levels)?;
        let first: Vec<Vec<f64>> = (groups.iter())
            .map(|g| vec![0.0; g.faces.len() + g.boundary_faces.len()])
            .collect();
        let fluxes = first.iter().map(Vec::len).max().unwrap_or(0);
        let inflow: Vec<Vec<Neumaier>> = (groups.iter())
            .map(|g| vec![Neumaier::default(); g.boundary_faces.len()])
            .collect();
        let cells = plan.cells();
        let (own_rate, fine_rate) = capacities(plan);
        Ok(Cpu {
            u: vec![plan.initial; cells],
            register: vec![0.0; cells],
            predicted: vec![plan.initial; cells],
            ceiling: vec![f64::INFINITY; cells],
            own_rate,
            fine_rate,
            groups,
            local: vec![0.0; cells],
            local_register: vec![0.0; cells],
            local_predicted: vec![0.0; cells],
            local_ceiling: vec![0.0; cells],
            stage: vec![0.0; cells],
            next: vec![0.0; cells],
            next_register: vec![0.0; cells],
            first,
            second: vec![0.0; fluxes],
            outflow: inflow.clone(),
            inflow,
            continuity: Neumaier::default(),
        })
    }

    /// One base step from `t` by `h` s over the `2^max` substeps of `h / 2^max`. At each
    /// substep boundary `s` the levels whose interval ends there (`s` a multiple of `2^(max -
    /// l)`) finish their step from the finest level down ([`Cpu::finish`]), then the levels
    /// whose interval starts there begin theirs from the coarsest level up ([`Cpu::begin`]).
    pub(crate) fn step(&mut self, plan: &TransportPlan, t: f64, h: f64) {
        let max = u32::from(plan.levels.max);
        let substep = h * 0.5f64.powi(max as i32);
        let span = |l: u32| 1u64 << (max - l);
        let level_step = |l: u32| h * 0.5f64.powi(l as i32);
        let last = 1u64 << max;
        for s in 0..=last {
            // The levels whose interval ends or starts at `s`: `l >= max - trailing_zeros(s)`.
            let lowest = max - s.trailing_zeros().min(max);
            if s > 0 {
                for l in (lowest..=max).rev() {
                    let at = t + (s - span(l)) as f64 * substep;
                    self.finish(plan, l as usize, s, at, level_step(l));
                }
            }
            if s < last {
                for l in lowest..=max {
                    self.begin(plan, l as usize, s, t + s as f64 * substep, level_step(l));
                }
            }
        }
    }

    /// The first stage of the step of the cells of level `l` from `t` by `h` s, at substep `s`
    /// of the base step: the fluxes `F0` of the level's faces from the concentrations and the
    /// inflow at `t`, kept until [`Cpu::finish`]. The group's cells of finer levels are at `t`
    /// as well; those of coarser levels, mid-interval, are read at `t` ([`read`]).
    ///
    /// Below the finest level each cell of the level sets its prediction to
    /// `A = u + h (sum(+-F0) + d u) / S` and its [`ceiling`]; each cell of level `l - 1` whose
    /// interval starts here as well adds `2 h sum(+-F0) / S` of its faces of level `l` to its
    /// prediction, which then is a forward Euler step over its interval with all its faces.
    fn begin(&mut self, plan: &TransportPlan, l: usize, s: u64, t: f64, h: f64) {
        let group = &self.groups[l];
        if group.is_empty() {
            return;
        }
        let levels = &plan.levels;
        let max = usize::from(levels.max);
        let n = group.cells.len();
        let first = &mut self.first[l];
        if max == 0 {
            fluxes(group, &plan.boundaries, &self.u, t, first);
            return;
        }
        let (u, predicted, ceiling) = (&self.u, &self.predicted, &self.ceiling);
        let cells = &group.cells;
        self.local[..n]
            .par_chunks_mut(BLOCK)
            .enumerate()
            .for_each(|(b, local)| {
                for (i, x) in local.iter_mut().enumerate() {
                    let c = cells[b * BLOCK + i] as usize;
                    *x = read(levels, u, predicted, ceiling, c, l, s, Side::Start);
                }
            });
        let local = &self.local[..n];
        fluxes(group, &plan.boundaries, local, t, first);
        // The cells of the finest level are read by no finer level; those of the level below
        // take the share of this level's faces at the start of their own interval only.
        let predicts = l < max;
        let below_starts = l > 0 && s.is_multiple_of(1u64 << (max - l + 1));
        if !predicts && !below_starts {
            return;
        }
        let below = |c: usize| below_starts && usize::from(levels.cell[cells[c] as usize]) + 1 == l;
        let (own_rate, fine_rate) = (&self.own_rate, &self.fine_rate);
        let first = &*first;
        (self.local_predicted[..n].par_chunks_mut(BLOCK))
            .zip(self.local_ceiling[..n].par_chunks_mut(BLOCK))
            .enumerate()
            .for_each(|(b, (p, top))| {
                for (i, (p, top)) in p.iter_mut().zip(top).enumerate() {
                    let c = b * BLOCK + i;
                    if group.own[c] && predicts {
                        let g = cells[c] as usize;
                        let u0 = local[c];
                        let net = net(group, first, c) + group.continuity[c] * u0;
                        let a = u0 + h * net / group.storage[c];
                        *p = a;
                        *top = self::ceiling(u0, a, h * own_rate[g], h * fine_rate[g]);
                    } else if below(c) {
                        *p = 2.0 * h * net(group, first, c) / group.storage[c];
                    }
                }
            });
        for (i, &c) in cells.iter().enumerate() {
            let c = c as usize;
            if group.own[i] && predicts {
                self.predicted[c] = self.local_predicted[i];
                self.ceiling[c] = self.local_ceiling[i];
            } else if below(i) {
                self.predicted[c] += self.local_predicted[i];
            }
        }
    }

    /// The end of the step of Heun's method of the cells of level `l` from `t` by `h` s that
    /// [`Cpu::begin`] started, at substep `s` of the base step (the end of the interval), with
    /// their faces of level `l`, their registers `R` and their continuity residuals `d`
    /// compensated: the stage `u* = u + (h (sum(+-F0) + d u) + R) / S`, the fluxes `F1` from
    /// `u*` and the inflow at `t + h`, and `u + (h (sum(+-(F0 + F1) / 2) + d (u + u*) / 2) + R)
    /// / S`, the register emptied. For `F1` the group's cells of finer levels are at `t + h`
    /// already; those of coarser levels are read at `t + h` ([`read`]); they keep their
    /// concentration, and those of the level below add `h sum(+-(F0 + F1) / 2)` of their faces
    /// of level `l` to their registers. The boundary faces' amounts `h (F0 + F1) / 2` go to
    /// their inflow or outflow, and the compensation's `sum_c h d_c (u_c + u*_c) / 2` to the
    /// continuity amount. With more than one level the group is gathered from the cells and
    /// scattered back.
    fn finish(&mut self, plan: &TransportPlan, l: usize, s: u64, t: f64, h: f64) {
        let group = &self.groups[l];
        if group.is_empty() {
            return;
        }
        let levels = &plan.levels;
        let n = group.cells.len();
        let whole = levels.max == 0;
        if !whole {
            let (u, register) = (&self.u, &self.register);
            let (predicted, ceiling) = (&self.predicted, &self.ceiling);
            let cells = &group.cells;
            (self.local[..n].par_chunks_mut(BLOCK))
                .zip(self.local_register[..n].par_chunks_mut(BLOCK))
                .zip(self.stage[..n].par_chunks_mut(BLOCK))
                .enumerate()
                .for_each(|(b, ((local, local_register), stage))| {
                    for (i, ((x, r), v)) in (local.iter_mut())
                        .zip(local_register)
                        .zip(stage)
                        .enumerate()
                    {
                        let c = cells[b * BLOCK + i] as usize;
                        (*x, *r) = (u[c], register[c]);
                        *v = read(levels, u, predicted, ceiling, c, l, s, Side::End);
                    }
                });
        }
        let (u, register): (&[f64], &[f64]) = if whole {
            (&self.u, &self.register)
        } else {
            (&self.local[..n], &self.local_register[..n])
        };
        let first = &self.first[l];
        let second = &mut self.second[..first.len()];
        let (stage, next) = (&mut self.stage[..n], &mut self.next[..n]);
        let next_register = &mut self.next_register[..n];
        update(group, u, first, h, u, register, stage, None);
        fluxes(group, &plan.boundaries, stage, t + h, second);
        (second.par_chunks_mut(BLOCK).zip(first.par_chunks(BLOCK))).for_each(|(second, first)| {
            for (s, f) in second.iter_mut().zip(first) {
                *s = 0.5 * (*f + *s);
            }
        });
        let mean = &second[group.faces.len()..];
        (self.inflow[l].par_chunks_mut(BLOCK))
            .zip(self.outflow[l].par_chunks_mut(BLOCK))
            .zip(mean.par_chunks(BLOCK))
            .for_each(|((inflow, outflow), mean)| {
                for ((i, o), f) in inflow.iter_mut().zip(outflow).zip(mean) {
                    let amount = h * f;
                    if amount >= 0.0 {
                        i.add(amount);
                    } else {
                        o.add(-amount);
                    }
                }
            });
        self.continuity.merge(compensation(group, u, stage, h));
        update(
            group,
            u,
            second,
            h,
            stage,
            register,
            next,
            Some(next_register),
        );
        if whole {
            std::mem::swap(&mut self.u, &mut self.next);
            std::mem::swap(&mut self.register, &mut self.next_register);
        } else {
            for (i, &c) in group.cells.iter().enumerate() {
                if group.own[i] {
                    (self.u[c as usize], self.register[c as usize]) = (self.next[i], 0.0);
                } else {
                    self.register[c as usize] = self.next_register[i];
                }
            }
        }
    }

    /// The amounts in mM um^3 of the tissue's blood and of the lumen, `sum_c S_c u_c`: between
    /// base steps every level has just stepped and every register is empty.
    pub(crate) fn amounts(&self, plan: &TransportPlan) -> (f64, f64) {
        let tissue = plan.tissue_cells;
        let blood = amount(&plan.storage[..tissue], &self.u[..tissue]);
        let lumen = amount(&plan.storage[tissue..], &self.u[tissue..]);
        (blood, lumen)
    }

    /// The amounts in mM um^3 that entered and left through each boundary since time 0, each a
    /// compensated sum over its faces in the plan's order.
    pub(crate) fn totals(&self, plan: &TransportPlan) -> (Vec<f64>, Vec<f64>) {
        let faces = plan.boundary_faces.len();
        let (mut inflow_of, mut outflow_of) = (vec![0.0; faces], vec![0.0; faces]);
        for (g, group) in self.groups.iter().enumerate() {
            for (k, &b) in group.boundary_index.iter().enumerate() {
                inflow_of[b as usize] = self.inflow[g][k].value();
                outflow_of[b as usize] = self.outflow[g][k].value();
            }
        }
        let n = plan.boundaries.len();
        let mut inflow = vec![Neumaier::default(); n];
        let mut outflow = vec![Neumaier::default(); n];
        for (b, face) in plan.boundary_faces.iter().enumerate() {
            inflow[face.boundary as usize].add(inflow_of[b]);
            outflow[face.boundary as usize].add(outflow_of[b]);
        }
        let values = |sums: Vec<Neumaier>| sums.into_iter().map(Neumaier::value).collect();
        (values(inflow), values(outflow))
    }

    /// The amount in mM um^3 the compensation of the continuity residual added since time 0
    /// (negative where it removed).
    pub(crate) fn continuity(&self) -> f64 {
        self.continuity.value()
    }
}

/// The concentration of cell `c` that the group of level `l` reads at substep `s` from `side`
/// of its interval: a cell of level `l` or finer is at that time already, its value `u`; a cell
/// of a coarser level `k` is within its interval, at the fraction `theta` of it, and reads
/// `min((1 - theta) u + theta P, ceiling)` with its prediction `P` (its value at `theta = 0`).
/// The read is linear in time between the interval's ends as Heun's stages see them, which keeps
/// the coupling of the levels second order in time.
#[allow(clippy::too_many_arguments)]
fn read(
    levels: &Levels,
    u: &[f64],
    predicted: &[f64],
    ceiling: &[f64],
    c: usize,
    l: usize,
    s: u64,
    side: Side,
) -> f64 {
    let k = usize::from(levels.cell[c]);
    if k >= l {
        return u[c];
    }
    let span = 1u64 << (usize::from(levels.max) - k);
    let into = match side {
        Side::Start => s % span,
        Side::End => (s - 1) % span + 1,
    };
    if into == 0 {
        return u[c];
    }
    let theta = into as f64 / span as f64;
    ((1.0 - theta) * u[c] + theta * predicted[c]).min(ceiling[c])
}

/// The highest concentration the finer level may read for a cell with the concentration `u` and
/// `A = u + h (sum(+-F0) + d u) / S` at the start of its interval of `h` s, with `own = h K_own /
/// S` and `fine = h K_fine / S` of its [`capacities`]: `max(u, min(A, (u + rho A) / (1 + rho)) /
/// fine)` with `rho = 1 - own`, infinite without faces of the finer level.
///
/// The cell's outflow through the finer level's faces over the interval, `R_out`, is at most
/// `fine S` times the highest concentration they read. Its stage `u* = A + (R_in - R_out) / S` is
/// not negative where `R_out <= S A`, and its new concentration
/// `u / 2 + u* / 2 + (h (sum(+-F1) + d u*) + R_in - R_out) / (2 S)`, at least
/// `u / 2 + rho u* / 2 + (R_in - R_out) / (2 S)`, is not negative where
/// `R_out <= S (u + rho A) / (1 + rho)`. As `A >= rho u` and `rho >= fine` (the step is
/// stable), the bound is at least `u`: the cell's value at the start of its interval is always
/// within it, and the bound only takes effect where a prediction rises fast above it.
fn ceiling(u: f64, a: f64, own: f64, fine: f64) -> f64 {
    if fine <= 0.0 {
        return f64::INFINITY;
    }
    let rho = 1.0 - own;
    u.max(a.min((u + rho * a) / (1.0 + rho)) / fine)
}

/// `K / S` of each cell of `plan`, over its faces of its own level with its boundary faces and
/// its continuity residual, and over its faces of the level above its own, in 1/s (its well links
/// among its faces, each cell's in the order of its row): `K` bounds the cell's outflow by `K u`,
/// a face's `2 q + D` where the cell is its upwind cell (the MUSCL face value is at most twice the
/// cell's), `D` where it is the downwind one, a boundary face's outflow `max(0, -q) + D` and the
/// continuity's `max(0, -d)`. Their sum is at most twice the cell's rate, so `h K / S <= 2 cfl <=
/// 1` within its level's step `h`.
pub(crate) fn capacities(plan: &TransportPlan) -> (Vec<f64>, Vec<f64>) {
    let levels = &plan.levels;
    let mut own: Vec<f64> = (plan.continuity.iter()).map(|&d| (-d).max(0.0)).collect();
    let mut fine = vec![0.0; plan.cells()];
    for (f, face) in plan.faces.iter().enumerate() {
        for (c, k) in [
            (face.up as usize, 2.0 * face.flow + face.diffusive),
            (face.down as usize, face.diffusive),
        ] {
            if levels.face[f] > levels.cell[c] {
                fine[c] += k;
            } else {
                own[c] += k;
            }
        }
    }
    // The well links after the faces, each cell's in the order of its row, as faces without
    // diffusion.
    if plan.wells.is_some() {
        (own.par_iter_mut().zip(&mut fine).enumerate()).for_each(|(c, (own, fine))| {
            let level = levels.cell[c];
            plan.well_links_of(c, |link, node| {
                let other = plan.other_cell(&link, node) as usize;
                let k = if node == link.node_up() {
                    2.0 * link.flow() + 0.0
                } else {
                    0.0
                };
                if levels.cell[other] > level {
                    *fine += k;
                } else {
                    *own += k;
                }
            });
        });
    }
    for face in &plan.boundary_faces {
        own[face.cell as usize] += (-face.flow).max(0.0) + face.diffusive;
    }
    let per_storage =
        |k: Vec<f64>| -> Vec<f64> { k.iter().zip(&plan.storage).map(|(k, s)| k / s).collect() };
    (per_storage(own), per_storage(fine))
}

/// The fluxes of every face of `group` with the concentrations `u` of its cells and the inflow
/// of `boundaries` at `t` into `out`: the faces', then the boundary faces'.
fn fluxes(group: &Group, boundaries: &[Boundary], u: &[f64], t: f64, out: &mut [f64]) {
    let (inner, outer) = out.split_at_mut(group.faces.len());
    (inner
        .par_chunks_mut(BLOCK)
        .zip(group.faces.par_chunks(BLOCK)))
    .for_each(|(out, faces)| {
        for (o, face) in out.iter_mut().zip(faces) {
            *o = face_flux(face, u);
        }
    });
    let outside: Vec<f64> = boundaries.iter().map(|b| b.inflow.at(t)).collect();
    (outer
        .par_chunks_mut(BLOCK)
        .zip(group.boundary_faces.par_chunks(BLOCK)))
    .for_each(|(out, faces)| {
        for (o, face) in out.iter_mut().zip(faces) {
            *o = boundary_flux(face, u, outside[face.boundary as usize]);
        }
    });
}

/// The net flux into the cell `c` of `group` with the `fluxes` of its faces: summed over its
/// faces in the order of its row, a face's flux added where the cell is its downwind cell (or
/// its boundary face's cell) and taken where it is the upwind one.
fn net(group: &Group, fluxes: &[f64], c: usize) -> f64 {
    let n_faces = group.faces.len();
    let mut net = 0.0;
    for &f in &group.links[group.offsets[c]..group.offsets[c + 1]] {
        let f = f as usize;
        let q = fluxes[f];
        net += if f >= n_faces || group.faces[f].down as usize == c {
            q
        } else {
            -q
        };
    }
    net
}

/// `base + (h (net + d (base + other) / 2) + R) / S` of every cell of the level in `group` into
/// `out`, with the cell's net flux ([`net`]) of `fluxes`, its continuity residual `d` and its
/// register `R`; `base` for a cell of another level. With `registers`, a step's end: the
/// level's registers emptied, the others increased by `h net` (0 for a far cell alone). For a
/// constant field the fluxes of a cell's faces of all levels sum to `-u d` to rounding
/// ([`TransportPlan::continuity`]), and the cell stays constant.
#[allow(clippy::too_many_arguments)]
fn update(
    group: &Group,
    base: &[f64],
    fluxes: &[f64],
    h: f64,
    other: &[f64],
    register: &[f64],
    out: &mut [f64],
    registers: Option<&mut [f64]>,
) {
    let value = |c: usize, net: f64| {
        let compensated = group.continuity[c] * (0.5 * (base[c] + other[c]));
        base[c] + (h * (net + compensated) + register[c]) / group.storage[c]
    };
    match registers {
        None => out.par_chunks_mut(BLOCK).enumerate().for_each(|(b, out)| {
            for (n, o) in out.iter_mut().enumerate() {
                let c = b * BLOCK + n;
                if group.own[c] {
                    *o = value(c, net(group, fluxes, c));
                }
            }
        }),
        Some(registers) => (out
            .par_chunks_mut(BLOCK)
            .zip(registers.par_chunks_mut(BLOCK)))
        .enumerate()
        .for_each(|(b, (out, registers))| {
            for (n, (o, r)) in out.iter_mut().zip(registers).enumerate() {
                let c = b * BLOCK + n;
                let net = net(group, fluxes, c);
                if group.own[c] {
                    (*o, *r) = (value(c, net), 0.0);
                } else {
                    *r = register[c] + h * net;
                }
            }
        }),
    }
}

/// The amount `sum_c h d_c (u_c + v_c) / 2` the compensation adds in a step of `group` from `u`
/// with the stage `v`, a compensated sum over blocks of [`BLOCK`] cells merged in their order.
fn compensation(group: &Group, u: &[f64], v: &[f64], h: f64) -> Neumaier {
    let n = group.cells.len();
    let blocks: Vec<Neumaier> = (0..n.div_ceil(BLOCK))
        .into_par_iter()
        .map(|b| {
            let mut sum = Neumaier::default();
            for c in b * BLOCK..n.min((b + 1) * BLOCK) {
                sum.add(h * (group.continuity[c] * (0.5 * (u[c] + v[c]))));
            }
            sum
        })
        .collect();
    let mut total = Neumaier::default();
    for block in blocks {
        total.merge(block);
    }
    total
}

/// `sum_c S_c u_c`, a compensated sum over blocks of [`BLOCK`] cells, the blocks' sums merged in
/// their order.
pub(super) fn amount(storage: &[f64], u: &[f64]) -> f64 {
    let blocks: Vec<Neumaier> = (storage.par_chunks(BLOCK).zip(u.par_chunks(BLOCK)))
        .map(|(s, u)| {
            let mut sum = Neumaier::default();
            for (s, u) in s.iter().zip(u) {
                sum.add(s * u);
            }
            sum
        })
        .collect();
    let mut total = Neumaier::default();
    for block in blocks {
        total.merge(block);
    }
    total.value()
}
