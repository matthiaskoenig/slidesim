//! The multirate transport on the CPU, in double precision: Heun's method over the cells and
//! faces of each level of a [`TransportPlan`] ([`Group`]), every face's flux computed once per
//! stage and gathered by both its cells.
//!
//! A base step runs over the `2^max` substeps of the finest level. A level `l` steps by `dt /
//! 2^l` at the end of each of its intervals, after the finer levels' steps within it: the
//! cells of level `l` take a Heun step with their faces of level `l` and the register of their
//! faces of level `l + 1` (the time integral of those faces' fluxes over the interval, which
//! the finer level's steps applied to its own cells and registered here); the cells of level
//! `l - 1` beside them register the level's fluxes in turn. Each stage computes the flux of
//! every face of the level into an array (the faces in blocks on the threads of the rayon
//! pool), then each cell of the group sums the fluxes of its faces in the order of its
//! compressed row: no cell is written by two threads and no sum depends on the threads, so a
//! step gives the same bits on any number of them. With a single level the group is the whole
//! plan, no register is used and the base step is one Heun step.

use rayon::prelude::*;

use super::levels::{Group, groups};
use super::plan::{Boundary, BoundaryFace, Face, NONE, TransportPlan};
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
    /// The concentration of each cell in mM.
    pub(crate) u: Vec<f64>,
    /// The amount in mM um^3 each cell's faces of the level above its own moved into it since
    /// its last step (its register), which its next step adds.
    register: Vec<f64>,
    /// The faces and cells of each level.
    groups: Vec<Group>,
    /// The concentrations of a group's cells, gathered from `u`.
    local: Vec<f64>,
    /// The registers of a group's cells, gathered from `register`.
    local_register: Vec<f64>,
    /// The concentrations after the first stage.
    stage: Vec<f64>,
    /// The concentrations after the second stage, before they become the cells'.
    next: Vec<f64>,
    /// The registers after the step, before they become the cells'.
    next_register: Vec<f64>,
    /// The fluxes of the first stage: the group's faces', then its boundary faces'.
    first: Vec<f64>,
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

impl Cpu {
    /// The state of `plan` at its initial concentration.
    pub(crate) fn new(plan: &TransportPlan) -> Cpu {
        let groups = groups(plan, &plan.levels);
        let fluxes = (groups.iter())
            .map(|g| g.faces.len() + g.boundary_faces.len())
            .max()
            .unwrap_or(0);
        let inflow: Vec<Vec<Neumaier>> = (groups.iter())
            .map(|g| vec![Neumaier::default(); g.boundary_faces.len()])
            .collect();
        let cells = plan.cells();
        Cpu {
            u: vec![plan.initial; cells],
            register: vec![0.0; cells],
            groups,
            local: vec![0.0; cells],
            local_register: vec![0.0; cells],
            stage: vec![0.0; cells],
            next: vec![0.0; cells],
            next_register: vec![0.0; cells],
            first: vec![0.0; fluxes],
            second: vec![0.0; fluxes],
            outflow: inflow.clone(),
            inflow,
            continuity: Neumaier::default(),
        }
    }

    /// One base step from `t` by `h` s: over the `2^max` substeps of `h / 2^max`, at the end of
    /// substep `s` a Heun step of `h / 2^l` ([`Cpu::heun`]) of each level `l` whose interval
    /// ends there (`s + 1` a multiple of `2^(max - l)`), from the finest level down.
    pub(crate) fn step(&mut self, plan: &TransportPlan, t: f64, h: f64) {
        let max = u32::from(plan.levels.max);
        let substep = h * 0.5f64.powi(max as i32);
        for s in 1..=1u64 << max {
            // The levels whose interval ends at `s`: `l >= max - trailing_zeros(s)`.
            let lowest = max - s.trailing_zeros().min(max);
            for l in (lowest..=max).rev() {
                let start = s - (1u64 << (max - l));
                let at = t + start as f64 * substep;
                self.heun(plan, l as usize, at, h * 0.5f64.powi(l as i32));
            }
        }
    }

    /// One step of Heun's method of the cells of level `l` from `t` by `h` s, with their faces
    /// of level `l`, their registers `R` and their continuity residuals `d` compensated: the
    /// fluxes `F0` from the concentrations and the inflow at `t`, the stage
    /// `u* = u + (h (sum(+-F0) + d u) + R) / S`, the fluxes `F1` from `u*` and the inflow at
    /// `t + h`, and `u + (h (sum(+-(F0 + F1) / 2) + d (u + u*) / 2) + R) / S`, the register
    /// emptied. The group's cells of other levels keep their concentration through both stages;
    /// those of the level below add `h sum(+-(F0 + F1) / 2)` of their faces of level `l` to
    /// their registers. The boundary
    /// faces' amounts `h (F0 + F1) / 2` go to their inflow or outflow, and the compensation's
    /// `sum_c h d_c (u_c + u*_c) / 2` to the continuity amount. A group of a part of the cells is
    /// gathered from them and scattered back.
    fn heun(&mut self, plan: &TransportPlan, l: usize, t: f64, h: f64) {
        let group = &self.groups[l];
        if group.is_empty() {
            return;
        }
        let n = group.cells.len();
        let whole = group.whole(plan.cells());
        if !whole {
            let cells = &group.cells;
            (self.local[..n].par_chunks_mut(BLOCK))
                .zip(self.local_register[..n].par_chunks_mut(BLOCK))
                .enumerate()
                .for_each(|(b, (local, register))| {
                    for (i, (x, r)) in local.iter_mut().zip(register).enumerate() {
                        let c = cells[b * BLOCK + i] as usize;
                        (*x, *r) = (self.u[c], self.register[c]);
                    }
                });
        }
        let (u, register): (&[f64], &[f64]) = if whole {
            (&self.u, &self.register)
        } else {
            (&self.local[..n], &self.local_register[..n])
        };
        let n_fluxes = group.faces.len() + group.boundary_faces.len();
        let (first, second) = (&mut self.first[..n_fluxes], &mut self.second[..n_fluxes]);
        let (stage, next) = (&mut self.stage[..n], &mut self.next[..n]);
        let next_register = &mut self.next_register[..n];
        fluxes(group, &plan.boundaries, u, t, first);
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
            for ((&c, &x), &r) in (group.cells.iter())
                .zip(&self.next[..n])
                .zip(&self.next_register[..n])
            {
                (self.u[c as usize], self.register[c as usize]) = (x, r);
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
                *o = if group.own[c] {
                    value(c, net(group, fluxes, c))
                } else {
                    base[c]
                };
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
                (*o, *r) = if group.own[c] {
                    (value(c, net), 0.0)
                } else {
                    (base[c], register[c] + h * net)
                };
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
fn amount(storage: &[f64], u: &[f64]) -> f64 {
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
