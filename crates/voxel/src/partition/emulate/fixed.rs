//! The fixed point of single precision in the emulated sweep: the arithmetic of a device's sweep
//! in single precision (`kernels/sweep.cu`, "Single precision: the amounts in fixed point"),
//! operation for operation in `f32` and `i64`, so the emulation's values and amounts are the
//! device's bits.
//!
//! A cell's new value follows from the values at the step's start and the new values upwind, its
//! amount at the step's start and the flows and diffusive conductances rounded to float; the
//! amounts are booked once the values are known: each amount a face or a link moves, `rint(k x)`
//! of its float term `x` and `k = h 2^e`, added to the cell downwind and taken from the cell
//! upwind, each cell's diffusion and continuity added to it, the blood leaving through a boundary
//! face taken from its cell.

use std::sync::atomic::{AtomicI64, Ordering};

use rayon::prelude::*;

use crate::transport::TransportPlan;
use crate::transport::plan::NONE;
use crate::wells::BallSum;

/// The units of the float amount `x` at the scale `k`: `rint(k x)`, the product in float rounded
/// to the nearest integer, ties to even (`sweep.cu`'s `units`).
pub(crate) fn units(x: f32, k: f32) -> i64 {
    (x * k).round_ties_even() as i64
}

/// The constants and the residuals of a plan's sweep in single precision.
#[derive(Debug)]
pub(crate) struct Fixed {
    /// The exponent of the scale: a unit is `2^-e` mM um^3.
    pub(crate) e: i32,
    /// `2^e`.
    two_e: f32,
    /// `2^-e`.
    inv_two_e: f32,
    /// A tissue cell's storage per tissue fraction, `porosity volume` in float.
    sv: f32,
    /// A tissue cell's volume source per tissue fraction, `rate volume` in float.
    src: f32,
    /// The voxel of each tissue cell.
    voxel_of: Vec<u64>,
    /// The continuity residual of each cell as a device's build in single precision holds it
    /// ([`TransportPlan::net_outflows_single`]).
    residual: Vec<f32>,
    /// The sum of each node's in-flows as a device's build in single precision holds it
    /// ([`TransportPlan::node_in_flows_single`]).
    node_in_flow: Vec<f32>,
}

/// The sums of a cell's step in single precision.
#[derive(Debug, Clone, Copy)]
struct Sums {
    /// The out-flows of a tissue cell: the in-flows and the volume source.
    q_out: f32,
    /// The in-flows of a tissue cell times their upwind values.
    adv: f32,
    /// The diffusion of a tissue cell.
    dif: f32,
    /// The units a node's in-flows would carry at its value at the step's start, `rint(k q
    /// uc)` each (`sweep.cu`'s `node_even`).
    even: i64,
}

impl Fixed {
    /// The fixed point of `plan`'s sweep in single precision at the scale `2^-e`.
    pub(crate) fn new(plan: &TransportPlan, e: i32) -> Fixed {
        let volume = plan.grid.voxel_volume_um3();
        let mut voxel_of = vec![0u64; plan.tissue_cells];
        for (v, &c) in plan.voxel_cell.iter().enumerate() {
            if c != NONE {
                voxel_of[c as usize] = v as u64;
            }
        }
        Fixed {
            e,
            two_e: 2f32.powi(e),
            inv_two_e: 2f32.powi(-e),
            sv: (plan.porosity * volume) as f32,
            src: (plan.source_rate * volume) as f32,
            voxel_of,
            residual: plan.net_outflows_single(),
            node_in_flow: plan.node_in_flows_single(),
        }
    }

    /// The tissue fraction of the tissue cell `c`.
    fn tissue(&self, plan: &TransportPlan, c: usize) -> f32 {
        plan.fractions.tissue(self.voxel_of[c] as usize)
    }

    /// The storage of the cell `c` in float: a tissue cell's `porosity volume t`, a node's lumen.
    fn storage(&self, plan: &TransportPlan, c: usize) -> f32 {
        if c < plan.tissue_cells {
            self.sv * self.tissue(plan, c)
        } else {
            plan.storage[c] as f32
        }
    }

    /// The fixed-point amount of each cell of the values `u`, `rint(2^e S u)` (`sweep.cu`'s
    /// `set_amounts`).
    pub(crate) fn amounts_of(&self, plan: &TransportPlan, u: &[f64]) -> Vec<i64> {
        (0..plan.cells())
            .into_par_iter()
            .map(|c| units(self.storage(plan, c) * u[c] as f32, self.two_e))
            .collect()
    }

    /// The sums of the cell `c`'s step in the order of its row, `old` the value of a cell at the
    /// step's start, `ahead` the new value of a cell upwind of it, `start` and `end` the
    /// boundaries' inflow at the step's start and end; `moved(from, units)` with each amount the
    /// cell takes in, from the cell upwind (`None` for a boundary or the diffusion), at the scale
    /// `k`. A tissue cell's sums in float; a node's even amount alone (its in-flows' sum is the
    /// build's, [`Fixed::node_in_flow`]).
    #[allow(clippy::too_many_arguments)]
    fn sums(
        &self,
        plan: &TransportPlan,
        c: usize,
        old: &impl Fn(usize) -> f32,
        ahead: &impl Fn(usize) -> f32,
        start: &[f32],
        end: &[f32],
        k: f32,
        moved: &mut impl FnMut(Option<usize>, i64),
    ) -> Sums {
        let uc = old(c);
        let node = c >= plan.tissue_cells;
        let (faces, bounds) = plan.row(c);
        let (mut q_in, mut adv, mut dif, mut even) = (0.0f32, 0.0f32, 0.0f32, 0i64);
        // The tissue faces and the edges, in the order of the row.
        for &f in faces {
            let face = &plan.faces[f as usize];
            let (up, down) = (face.up as usize, face.down as usize);
            let flow = face.flow as f32;
            if down == c && flow > 0.0 {
                q_in += flow;
                let x = flow * ahead(up);
                adv += x;
                moved(Some(up), units(x, k));
                if node {
                    even += units(flow * uc, k);
                }
            }
            let d = face.diffusive as f32;
            if d > 0.0 {
                let other = if up == c { down } else { up };
                let x = d * (old(other) - uc);
                dif += x;
                moved(None, units(x, k));
            }
        }
        // The well links: a tissue cell's in the order of the wells, a node's per well in the
        // order of its box's voxels (amounts in integers, in any order).
        if let Some(wells) = &plan.wells {
            if !node {
                let v = self.voxel_of[c] as usize;
                wells.of_voxel_single(v, self.tissue(plan, c), |link| {
                    let q = link.q as f32;
                    if q > 0.0 {
                        let node = plan.other_cell(&link, false) as usize;
                        q_in += q;
                        let x = q * ahead(node);
                        adv += x;
                        moved(Some(node), units(x, k));
                    }
                });
            } else {
                for &w in wells.wells_of_node(c - plan.tissue_cells) {
                    wells.of_well_in_segments_single(w as usize, &plan.fractions, |_, _, link| {
                        let q = link.q as f32;
                        if q >= 0.0 || q.is_nan() {
                            return;
                        }
                        let flow = -q;
                        let voxel = plan.other_cell(&link, true) as usize;
                        moved(Some(voxel), units(flow * ahead(voxel), k));
                        even += units(flow * uc, k);
                    });
                }
            }
        }
        // The boundary faces: a tissue cell's bead links, a node's roots.
        let n_faces = plan.faces.len();
        for &f in bounds {
            let face = &plan.boundary_faces[f as usize - n_faces];
            let b = face.boundary as usize;
            let flow = face.flow as f32;
            if flow > 0.0 {
                q_in += flow;
                let x = flow * end[b];
                adv += x;
                moved(None, units(x, k));
                if node {
                    even += units(flow * uc, k);
                }
            }
            let d = face.diffusive as f32;
            if d > 0.0 {
                let x = d * (start[b] - uc);
                dif += x;
                moved(None, units(x, k));
            }
        }
        let q_out = match plan.source.get(c) {
            Some(&source) if source != 0.0 => q_in + self.src * self.tissue(plan, c),
            Some(_) => q_in + 0.0,
            None => q_in,
        };
        Sums {
            q_out,
            adv,
            dif,
            even,
        }
    }

    /// The least denominator `S + h q_out` in float of the tissue cells after the step `h`, as
    /// the sweep computes it (`new_value_fixed`): the sweep's update divides by it, so it must be
    /// above 0 (infinite without tissue cells).
    pub(crate) fn least_denominator(&self, plan: &TransportPlan, h: f32) -> f32 {
        let zero = |_: usize| 0.0f32;
        let (start, end) = (
            vec![0.0f32; plan.boundaries.len()],
            vec![0.0; plan.boundaries.len()],
        );
        (0..plan.tissue_cells)
            .into_par_iter()
            .map(|c| {
                let s = self.sums(plan, c, &zero, &zero, &start, &end, 0.0, &mut |_, _| {});
                self.storage(plan, c) + h * s.q_out
            })
            .reduce(|| f32::INFINITY, f32::min)
    }

    /// The new value of the cell `c` of the value `uc` and the amount `amount` at the step's start
    /// after the step `h` ([`Fixed::sums`]'s arguments): `sweep.cu`'s `new_value_fixed` of a
    /// tissue cell, `node_fixed` of a node.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn value(
        &self,
        plan: &TransportPlan,
        c: usize,
        amount: i64,
        old: &impl Fn(usize) -> f32,
        ahead: &impl Fn(usize) -> f32,
        start: &[f32],
        end: &[f32],
        h: f32,
    ) -> f32 {
        let k = h * self.two_e;
        let mut num = amount;
        let s = self.sums(plan, c, old, ahead, start, end, k, &mut |_, x| num += x);
        let uc = old(c);
        let storage = self.storage(plan, c);
        let held = units(storage * uc, self.two_e);
        if c >= plan.tissue_cells {
            // The increment form in integers, of the in-flows' sum the build holds.
            let increment = (num - held - s.even) as f32 * self.inv_two_e;
            let den = storage + h * self.node_in_flow[c - plan.tissue_cells];
            let value = uc + increment / den;
            return if value < 0.0 { 0.0 } else { value };
        }
        let r = (amount - held) as f32 * self.inv_two_e;
        let mut increment = h * ((s.adv + s.dif) - s.q_out * uc);
        increment += r;
        let den = storage + h * s.q_out;
        let value = uc + increment / den;
        if value < 0.0 { 0.0 } else { value }
    }

    /// The amounts after the step `h` from the values `old` and the amounts `amounts` at its
    /// start to the new values `next`: per cell the amounts it takes in and its continuity's,
    /// less those its out-flows carry (each the cell downwind's to the unit) and the blood leaving
    /// through its boundary faces.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn book(
        &self,
        plan: &TransportPlan,
        old: &[f64],
        next: &[f64],
        amounts: &[i64],
        start: &[f32],
        end: &[f32],
        h: f32,
    ) -> Vec<i64> {
        let k = h * self.two_e;
        let delta: Vec<AtomicI64> = (0..plan.cells()).map(|_| AtomicI64::new(0)).collect();
        let old_of = |c: usize| old[c] as f32;
        let next_of = |c: usize| next[c] as f32;
        let n_faces = plan.faces.len();
        (0..plan.cells()).into_par_iter().for_each(|c| {
            let mut own = 0i64;
            self.sums(
                plan,
                c,
                &old_of,
                &next_of,
                start,
                end,
                k,
                &mut |from, units| {
                    own += units;
                    if let Some(u) = from {
                        delta[u].fetch_sub(units, Ordering::Relaxed);
                    }
                },
            );
            let value = next_of(c);
            own += units(self.residual[c] * value, k);
            // The blood leaving through the cell's boundary faces (`book_face_fixed`).
            let (_, bounds) = plan.row(c);
            for &f in bounds {
                let flow = plan.boundary_faces[f as usize - n_faces].flow as f32;
                if flow < 0.0 {
                    own -= units((-flow) * value, k);
                }
            }
            delta[c].fetch_add(own, Ordering::Relaxed);
        });
        (amounts.iter().zip(&delta))
            .map(|(a, d)| a + d.load(Ordering::Relaxed))
            .collect()
    }
}

impl TransportPlan {
    /// The continuity residual of each cell as a device's build in single precision holds it
    /// (`kernels/plan.cu`'s `tissue_rows` and `node_rows` with REAL float): the net inflow over its
    /// faces, each face's flow rounded to float, its well links' flows those of single precision
    /// ([`crate::wells::link_flow_single`]), summed in double in the order of its row (a node's
    /// links of each of its wells in the shape of every ball sum), negated, less its volume source
    /// rounded to float, rounded to float.
    pub(crate) fn net_outflows_single(&self) -> Vec<f32> {
        let n_faces = self.faces.len();
        let held = |q: f64| f64::from(q as f32);
        let voxel_of: Vec<usize> = {
            let mut voxel_of = vec![0usize; self.tissue_cells];
            for (v, &c) in self.voxel_cell.iter().enumerate() {
                if c != NONE {
                    voxel_of[c as usize] = v;
                }
            }
            voxel_of
        };
        (0..self.cells())
            .into_par_iter()
            .map_init(BallSum::default, |scratch, c| {
                let mut inflow = 0.0;
                let (faces, bounds) = self.row(c);
                for &f in faces {
                    let face = &self.faces[f as usize];
                    inflow += if face.down as usize == c {
                        held(face.flow)
                    } else {
                        -held(face.flow)
                    };
                }
                if let Some(wells) = &self.wells {
                    if c >= self.tissue_cells {
                        for &w in wells.wells_of_node(c - self.tissue_cells) {
                            let w = w as usize;
                            scratch.start(wells.box_rows(w));
                            wells.of_well_in_segments_single(
                                w,
                                &self.fractions,
                                |row, segment, link| scratch.add(row, segment, -held(link.q)),
                            );
                            inflow += scratch.finish();
                        }
                    } else {
                        let v = voxel_of[c];
                        wells.of_voxel_single(v, self.fractions.tissue(v), |link| {
                            inflow += held(link.q);
                        });
                    }
                }
                for &f in bounds {
                    inflow += held(self.boundary_faces[f as usize - n_faces].flow);
                }
                let residual = match self.source.get(c) {
                    Some(&source) => -inflow - held(source),
                    None => -inflow,
                };
                residual as f32
            })
            .collect()
    }

    /// The sum of each node's in-flows as a device's build in single precision holds it
    /// (`kernels/plan.cu`'s `node_rows` with REAL float), the single precision sweep's `q_in` of
    /// the node: its in-flows over its faces (each face's flow rounded to float) and its roots
    /// and the flows into it of its well links (those of single precision,
    /// `crate::wells::link_flow_single`, each of a link out of it 0, in the shape of every ball
    /// sum), summed in double in the order of its row (`TransportPlan::net_outflows_single`'s,
    /// of the in-flows alone) and rounded to float, in the order of the nodes.
    pub fn node_in_flows_single(&self) -> Vec<f32> {
        let n_faces = self.faces.len();
        let held = |q: f64| f64::from(q as f32);
        let into = |q: f64| if q > 0.0 { q } else { 0.0 };
        (self.tissue_cells..self.cells())
            .into_par_iter()
            .map_init(BallSum::default, |scratch, c| {
                let mut inflow = 0.0;
                let (faces, bounds) = self.row(c);
                for &f in faces {
                    let face = &self.faces[f as usize];
                    let q = if face.down as usize == c {
                        held(face.flow)
                    } else {
                        -held(face.flow)
                    };
                    if q > 0.0 {
                        inflow += q;
                    }
                }
                if let Some(wells) = &self.wells {
                    for &w in wells.wells_of_node(c - self.tissue_cells) {
                        let w = w as usize;
                        scratch.start(wells.box_rows(w));
                        wells.of_well_in_segments_single(
                            w,
                            &self.fractions,
                            |row, segment, link| {
                                scratch.add(row, segment, into(-held(link.q)));
                            },
                        );
                        inflow += scratch.finish();
                    }
                }
                for &f in bounds {
                    let q = held(self.boundary_faces[f as usize - n_faces].flow);
                    if q > 0.0 {
                        inflow += q;
                    }
                }
                inflow as f32
            })
            .collect()
    }
}
