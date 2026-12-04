//! The single-rate transport on the CPU, in double precision: Heun's method over the faces of a
//! [`TransportPlan`], every face's flux computed once per stage and gathered by both its cells.
//!
//! Each stage computes the flux of every face into an array (the faces in blocks on the threads
//! of the rayon pool), then each cell sums the fluxes of its faces in the order of its compressed
//! row: no cell is written by two threads and no sum depends on the threads, so a step gives the
//! same bits on any number of them.

use rayon::prelude::*;

use super::plan::{BoundaryFace, Face, NONE, TransportPlan};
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
    /// The concentrations after the first stage.
    stage: Vec<f64>,
    /// The concentrations after the second stage, before they become `u`.
    next: Vec<f64>,
    /// The fluxes of the first stage: the faces', then the boundary faces'.
    first: Vec<f64>,
    /// The fluxes of the second stage, then the mean of the two.
    second: Vec<f64>,
    /// The amount that entered through each boundary face, in mM um^3.
    inflow: Vec<f64>,
    /// The amount that left through each boundary face, in mM um^3.
    outflow: Vec<f64>,
    /// The amount the compensation of the continuity residual added, in mM um^3.
    continuity: Neumaier,
}

impl Cpu {
    /// The state of `plan` at its initial concentration.
    pub(crate) fn new(plan: &TransportPlan) -> Cpu {
        let fluxes = plan.faces.len() + plan.boundary_faces.len();
        let boundary = plan.boundary_faces.len();
        Cpu {
            u: vec![plan.initial; plan.cells()],
            stage: vec![0.0; plan.cells()],
            next: vec![0.0; plan.cells()],
            first: vec![0.0; fluxes],
            second: vec![0.0; fluxes],
            inflow: vec![0.0; boundary],
            outflow: vec![0.0; boundary],
            continuity: Neumaier::default(),
        }
    }

    /// One step of Heun's method from `t` by `h` s with the continuity residual `d` of each
    /// cell compensated: the fluxes `F0` from the concentrations and the inflow at `t`, the
    /// stage `u* = u + h (sum(+-F0) + d u) / S`, the fluxes `F1` from `u*` and the inflow at
    /// `t + h`, and `u + h (sum(+-(F0 + F1) / 2) + d (u + u*) / 2) / S`; the boundary faces'
    /// amounts `h (F0 + F1) / 2` added to their inflow or outflow, and the compensation's
    /// `sum_c h d_c (u_c + u*_c) / 2` to the continuity amount.
    pub(crate) fn step(&mut self, plan: &TransportPlan, t: f64, h: f64) {
        fluxes(plan, &self.u, t, &mut self.first);
        update(plan, &self.u, &self.first, h, &self.u, &mut self.stage);
        fluxes(plan, &self.stage, t + h, &mut self.second);
        (self
            .second
            .par_chunks_mut(BLOCK)
            .zip(self.first.par_chunks(BLOCK)))
        .for_each(|(second, first)| {
            for (s, f) in second.iter_mut().zip(first) {
                *s = 0.5 * (*f + *s);
            }
        });
        let mean = &self.second[plan.faces.len()..];
        (self.inflow.par_chunks_mut(BLOCK))
            .zip(self.outflow.par_chunks_mut(BLOCK))
            .zip(mean.par_chunks(BLOCK))
            .for_each(|((inflow, outflow), mean)| {
                for ((i, o), f) in inflow.iter_mut().zip(outflow).zip(mean) {
                    let amount = h * f;
                    if amount >= 0.0 {
                        *i += amount;
                    } else {
                        *o -= amount;
                    }
                }
            });
        self.continuity
            .merge(compensation(plan, &self.u, &self.stage, h));
        update(plan, &self.u, &self.second, h, &self.stage, &mut self.next);
        std::mem::swap(&mut self.u, &mut self.next);
    }

    /// The amounts in mM um^3 of the tissue's blood and of the lumen.
    pub(crate) fn amounts(&self, plan: &TransportPlan) -> (f64, f64) {
        let tissue = plan.tissue_cells;
        let blood = amount(&plan.storage[..tissue], &self.u[..tissue]);
        let lumen = amount(&plan.storage[tissue..], &self.u[tissue..]);
        (blood, lumen)
    }

    /// The amounts in mM um^3 that entered and left through each boundary since time 0, each a
    /// compensated sum over its faces in their order.
    pub(crate) fn totals(&self, plan: &TransportPlan) -> (Vec<f64>, Vec<f64>) {
        let n = plan.boundaries.len();
        let mut inflow = vec![Neumaier::default(); n];
        let mut outflow = vec![Neumaier::default(); n];
        for (b, face) in plan.boundary_faces.iter().enumerate() {
            inflow[face.boundary as usize].add(self.inflow[b]);
            outflow[face.boundary as usize].add(self.outflow[b]);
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

/// The fluxes of every face of `plan` with the concentrations `u` and the inflow at `t` into
/// `out`: the faces', then the boundary faces'.
fn fluxes(plan: &TransportPlan, u: &[f64], t: f64, out: &mut [f64]) {
    let (inner, outer) = out.split_at_mut(plan.faces.len());
    (inner
        .par_chunks_mut(BLOCK)
        .zip(plan.faces.par_chunks(BLOCK)))
    .for_each(|(out, faces)| {
        for (o, face) in out.iter_mut().zip(faces) {
            *o = face_flux(face, u);
        }
    });
    let outside: Vec<f64> = plan.boundaries.iter().map(|b| b.inflow.at(t)).collect();
    (outer
        .par_chunks_mut(BLOCK)
        .zip(plan.boundary_faces.par_chunks(BLOCK)))
    .for_each(|(out, faces)| {
        for (o, face) in out.iter_mut().zip(faces) {
            *o = boundary_flux(face, u, outside[face.boundary as usize]);
        }
    });
}

/// `base + h (sum(+-flux) + d (base + other) / 2) / S` of every cell of `plan` into `out`,
/// with the cell's continuity residual `d`: each cell's fluxes summed over its faces in the
/// order of its row, a face's flux added where the cell is its downwind cell (or its boundary
/// face's cell) and taken where it is the upwind one. For a constant field the sum is `-u d`
/// bit for bit ([`TransportPlan::continuity`]), and the cell stays constant.
fn update(
    plan: &TransportPlan,
    base: &[f64],
    fluxes: &[f64],
    h: f64,
    other: &[f64],
    out: &mut [f64],
) {
    let n_faces = plan.faces.len();
    out.par_chunks_mut(BLOCK).enumerate().for_each(|(b, out)| {
        for (n, o) in out.iter_mut().enumerate() {
            let c = b * BLOCK + n;
            let mut net = 0.0;
            for &f in &plan.links[plan.offsets[c]..plan.offsets[c + 1]] {
                let f = f as usize;
                let q = fluxes[f];
                net += if f >= n_faces || plan.faces[f].down as usize == c {
                    q
                } else {
                    -q
                };
            }
            let compensated = plan.continuity[c] * (0.5 * (base[c] + other[c]));
            *o = base[c] + h * (net + compensated) / plan.storage[c];
        }
    });
}

/// The amount `sum_c h d_c (u_c + v_c) / 2` the compensation adds in a step from `u` with the
/// stage `v`, a compensated sum over blocks of [`BLOCK`] cells merged in their order.
fn compensation(plan: &TransportPlan, u: &[f64], v: &[f64], h: f64) -> Neumaier {
    let blocks: Vec<Neumaier> = (0..plan.cells().div_ceil(BLOCK))
        .into_par_iter()
        .map(|b| {
            let mut sum = Neumaier::default();
            for c in b * BLOCK..plan.cells().min((b + 1) * BLOCK) {
                sum.add(h * (plan.continuity[c] * (0.5 * (u[c] + v[c]))));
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
