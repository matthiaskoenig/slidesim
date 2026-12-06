//! The implicit transport on the CPU, in double precision: first-order upwind backward Euler,
//! solved exactly by one sweep over the wavefronts of the plan's order ([`SweepOrder`]), the
//! diffusion explicit. It is the reference a device's sweep equals bit for bit in double.
//!
//! A step of `dt` from `t` gives each cell `c` of storage `S_c` its value
//!
//! ```text
//! u_c' = u_c + dt (adv + dif - q_in u_c) / (S_c + dt q_in),   0 where that is below 0
//! q_in = sum over the in-flows of q_f
//! adv  = sum over the in-flows of q_f v_f,    v_f = u_up' (a boundary's inflow at t + dt)
//! dif  = sum over the diffusive faces of D_f (w_f - u_c),   w_f = u_nb (a bead's inflow at t)
//! ```
//!
//! the solution of `S_c (u_c' - u_c) = dt sum_in q_f (v_f - u_c') + dt dif`: the in-flows of a
//! cell come from cells of earlier wavefronts, whose new values the sweep has, and the
//! out-flows, which carry the cell's new value, are balanced by its in-flows and its continuity
//! residual `d_c` (R19, [`TransportPlan::continuity`]), which the cell drops at `u_c'`: the
//! amount `dt d_c u_c'` is added to the compensation's. The form of the update (an increment of
//! the value) keeps a value whose cell exchanges nothing bit for bit, and a constant field
//! constant. The sums run in the order of the cell's row: its tissue faces towards -z, -y, -x,
//! +x, +y, +z and its edges ascending, its well links, its boundary faces. A voxel's well links
//! are in the order of the wells; a node's over its wells in their order, each well's terms
//! summed along each row of its ball's box (along x, the rows by y and then z) and the rows' sums
//! combined in the shape of a tree ([`row_tree_sum`]), the shape a device sums a node's ball in.
//! In single precision a device carries the rounding of each new value as a remainder (R26),
//! `(S_c + dt q_in) (u_c'' - u_c')` of its value `u_c''` in double, into the cell's next step; in
//! double there is none.
//!
//! The boundary faces' amounts are summed per face over the steps (R27): blood entering carries
//! `dt q c_in(t + dt)` in, blood leaving `dt |q| u_c'` out, and an arterial or portal bead link's
//! diffusion `dt D (c_in(t) - u_c)` counts as inflow where it is positive and as outflow where it
//! is negative.
//!
//! The cells of a wavefront run in blocks on the threads of the rayon pool, each reading the
//! values at `t` and the new values of the earlier wavefronts and writing its own: no cell is
//! written by two threads and no value depends on the threads.

use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use super::cpu::amount;
use super::plan::{NONE, TransportPlan};
use super::wells::row_tree_sum;
use crate::perfusion::BLOCK;
use crate::perfusion::balance::Neumaier;

/// The cells of a wavefront a thread of the pool takes at once: a wavefront of at most this many
/// runs on the calling thread.
const CHUNK: usize = 64;

/// The state of an implicit transport on the CPU.
#[derive(Debug)]
pub(crate) struct Sweep {
    /// The concentration of each cell in mM.
    pub(crate) u: Vec<f64>,
    /// The concentration of each cell at the end of the step, the bits of an `f64`: the cells of
    /// a wavefront write theirs on the threads of the pool while the later ones read them.
    next: Vec<AtomicU64>,
    /// The amount that entered through each boundary face since time 0 in mM um^3, a
    /// compensated sum over the steps.
    inflow: Vec<Neumaier>,
    /// The amount that left through each boundary face since time 0 in mM um^3.
    outflow: Vec<Neumaier>,
    /// The amount the compensation of the continuity residual added since time 0 in mM um^3,
    /// per block of [`BLOCK`] cells: each block's a compensated sum over the steps of the block's
    /// sum of the step ([`Sweep::book`]), so a device sums the blocks apart, a warp each.
    continuity: Vec<Neumaier>,
    /// The slot of the first cell of each block of [`BLOCK`] cells, then the end of the slots: a
    /// tissue cell's slot its voxel, the node `n`'s the voxels' count plus `n`.
    block_slot: Vec<usize>,
}

/// What a cell's step reads: the plan, the values at the step's start and at its end, the step
/// and the boundaries' inflow at the start and at the end.
struct Step<'a> {
    /// The plan.
    plan: &'a TransportPlan,
    /// The values at the step's start.
    u: &'a [f64],
    /// The values at the step's end, of the cells of the earlier wavefronts.
    next: &'a [AtomicU64],
    /// The step in s.
    h: f64,
    /// The inflow concentration of each boundary at the step's start.
    start: &'a [f64],
    /// The inflow concentration of each boundary at the step's end.
    end: &'a [f64],
}

/// The sums of a node's well links' terms along the rows of a ball's box, reused from cell to
/// cell.
#[derive(Debug, Default)]
struct Rows {
    /// The in-flows of each row.
    q: Vec<f64>,
    /// The in-flows times their upwind values, of each row.
    adv: Vec<f64>,
}

impl Step<'_> {
    /// The new value of a cell of an earlier wavefront.
    fn ahead(&self, c: usize) -> f64 {
        f64::from_bits(self.next[c].load(Ordering::Relaxed))
    }

    /// The new value of the cell `c`, from the new values of the cells upwind of it.
    fn value(&self, c: usize, rows: &mut Rows) -> f64 {
        let plan = self.plan;
        let uc = self.u[c];
        let (mut q_in, mut adv, mut dif) = (0.0, 0.0, 0.0);
        let (faces, bounds) = plan.row(c);
        for &f in faces {
            let face = &plan.faces[f as usize];
            let (up, down) = (face.up as usize, face.down as usize);
            if down == c && face.flow > 0.0 {
                q_in += face.flow;
                adv += face.flow * self.ahead(up);
            }
            if face.diffusive > 0.0 {
                let other = if up == c { down } else { up };
                dif += face.diffusive * (self.u[other] - uc);
            }
        }
        if let Some(wells) = &plan.wells {
            if c < plan.tissue_cells {
                plan.well_links_of(c, |link, _| {
                    if link.q > 0.0 {
                        q_in += link.q;
                        adv += link.q * self.ahead(plan.other_cell(&link, false) as usize);
                    }
                });
            } else {
                let tissue = &plan.tissue;
                for &w in wells.wells_of_node(c - plan.tissue_cells) {
                    let w = w as usize;
                    let n = wells.box_rows(w);
                    rows.q.clear();
                    rows.q.resize(n, 0.0);
                    rows.adv.clear();
                    rows.adv.resize(n, 0.0);
                    wells.of_well_in_rows(w, tissue, |row, link| {
                        if link.q < 0.0 {
                            let q = -link.q;
                            rows.q[row] += q;
                            rows.adv[row] += q * self.ahead(plan.other_cell(&link, true) as usize);
                        }
                    });
                    q_in += row_tree_sum(&rows.q);
                    adv += row_tree_sum(&rows.adv);
                }
            }
        }
        let n_faces = plan.faces.len();
        for &f in bounds {
            let face = &plan.boundary_faces[f as usize - n_faces];
            let b = face.boundary as usize;
            if face.flow > 0.0 {
                q_in += face.flow;
                adv += face.flow * self.end[b];
            }
            if face.diffusive > 0.0 {
                dif += face.diffusive * (self.start[b] - uc);
            }
        }
        let h = self.h;
        let value = uc + h * (adv + dif - q_in * uc) / (plan.storage[c] + h * q_in);
        // Within the diffusion bound the new value is a convex combination of values at least
        // 0, which only the rounding of a value of exactly 0 takes below it, by a few ulp of the
        // cell's value (a sum of many terms up to 5 to 8): the floor removes that rounding, and a
        // value further below or NaN is a step above the bound or a broken plan, not to pass
        // silently.
        debug_assert!(
            value >= -8.0 * f64::EPSILON * uc,
            "cell {c}: the new value {value} from {uc} is below 0 beyond rounding"
        );
        if value < 0.0 { 0.0 } else { value }
    }
}

impl Sweep {
    /// The state of `plan` at its initial concentration.
    pub(crate) fn new(plan: &TransportPlan) -> Sweep {
        let cells = plan.cells();
        let faces = plan.boundary_faces.len();
        Sweep {
            u: vec![plan.initial; cells],
            next: (0..cells).map(|_| AtomicU64::new(0)).collect(),
            inflow: vec![Neumaier::default(); faces],
            outflow: vec![Neumaier::default(); faces],
            continuity: vec![Neumaier::default(); cells.div_ceil(BLOCK)],
            block_slot: block_slots(plan),
        }
    }

    /// One step from `t` by `h` s: the sweep over the wavefronts, then the boundary faces'
    /// amounts and the compensation's, and the new values.
    pub(crate) fn step(&mut self, plan: &TransportPlan, t: f64, h: f64) {
        let inflow_at =
            |t: f64| -> Vec<f64> { plan.boundaries.iter().map(|b| b.inflow.at(t)).collect() };
        let (start, end) = (inflow_at(t), inflow_at(t + h));
        let step = Step {
            plan,
            u: &self.u,
            next: &self.next,
            h,
            start: &start,
            end: &end,
        };
        let order = &plan.order;
        for d in 0..order.depth() {
            let cells = order.wavefront(d);
            let run = |rows: &mut Rows, cells: &[u32]| {
                for &c in cells {
                    let value = step.value(c as usize, rows);
                    step.next[c as usize].store(value.to_bits(), Ordering::Relaxed);
                }
            };
            if cells.len() <= CHUNK {
                run(&mut Rows::default(), cells);
            } else {
                cells.par_chunks(CHUNK).for_each_init(Rows::default, run);
            }
        }
        self.book(plan, h, &start, &end);
    }

    /// The amounts of the step of `h` s that ended the sweep: each boundary face's, with the
    /// boundaries' inflow at the step's `start` and `end`, and the compensation's `sum_c h d_c
    /// u_c'` over each block of [`BLOCK`] cells merged into the block's sum over the steps; then
    /// the new values become the cells'. A block's sum of the step is that of a device's warp:
    /// the block's slots in 32 lanes, the lane `j` a compensated sum of the cells whose slots are
    /// `j` apart from the block's first by multiples of 32, in their order, and the lanes' sums
    /// merged in the order of the lanes.
    fn book(&mut self, plan: &TransportPlan, h: f64, start: &[f64], end: &[f64]) {
        let (u, next) = (&self.u, &self.next);
        let new = |c: usize| f64::from_bits(next[c].load(Ordering::Relaxed));
        (plan.boundary_faces.par_chunks(BLOCK))
            .zip(self.inflow.par_chunks_mut(BLOCK))
            .zip(self.outflow.par_chunks_mut(BLOCK))
            .for_each(|((faces, inflow), outflow)| {
                for ((face, i), o) in faces.iter().zip(inflow).zip(outflow) {
                    let (c, b) = (face.cell as usize, face.boundary as usize);
                    if face.flow > 0.0 {
                        i.add(h * (face.flow * end[b]));
                    } else if face.flow < 0.0 {
                        o.add(h * (-face.flow * new(c)));
                    }
                    if face.diffusive > 0.0 {
                        let amount = h * (face.diffusive * (start[b] - u[c]));
                        if amount >= 0.0 {
                            i.add(amount);
                        } else {
                            o.add(-amount);
                        }
                    }
                }
            });
        let (voxels, tissue_cells) = (plan.voxel_cell.len(), plan.tissue_cells);
        let block_slot = &self.block_slot;
        (self.u.par_chunks_mut(BLOCK))
            .zip(plan.continuity.par_chunks(BLOCK))
            .zip(self.next.par_chunks(BLOCK))
            .zip(self.continuity.par_iter_mut())
            .enumerate()
            .for_each(|(b, (((u, d), next), total))| {
                let (first, end) = (block_slot[b], block_slot[b + 1]);
                let mut lanes = [Neumaier::default(); 32];
                for slot in first..end {
                    let c = if slot < voxels {
                        match plan.voxel_cell[slot] {
                            NONE => continue,
                            c => c as usize,
                        }
                    } else {
                        tissue_cells + (slot - voxels)
                    };
                    let i = c - b * BLOCK;
                    let value = f64::from_bits(next[i].load(Ordering::Relaxed));
                    lanes[(slot - first) % 32].add(h * d[i] * value);
                    u[i] = value;
                }
                let mut sum = Neumaier::default();
                for lane in lanes {
                    sum.merge(lane);
                }
                total.merge(sum);
            });
    }

    /// The amounts in mM um^3 of the tissue's blood and of the lumen, `sum_c S_c u_c`.
    pub(crate) fn amounts(&self, plan: &TransportPlan) -> (f64, f64) {
        let tissue = plan.tissue_cells;
        let blood = amount(&plan.storage[..tissue], &self.u[..tissue]);
        let lumen = amount(&plan.storage[tissue..], &self.u[tissue..]);
        (blood, lumen)
    }

    /// The amounts in mM um^3 that entered and left through each boundary since time 0, each a
    /// compensated sum over its faces in the plan's order.
    pub(crate) fn totals(&self, plan: &TransportPlan) -> (Vec<f64>, Vec<f64>) {
        let n = plan.boundaries.len();
        let mut inflow = vec![Neumaier::default(); n];
        let mut outflow = vec![Neumaier::default(); n];
        for (b, face) in plan.boundary_faces.iter().enumerate() {
            inflow[face.boundary as usize].add(self.inflow[b].value());
            outflow[face.boundary as usize].add(self.outflow[b].value());
        }
        let values = |sums: Vec<Neumaier>| sums.into_iter().map(Neumaier::value).collect();
        (values(inflow), values(outflow))
    }

    /// The amount in mM um^3 the compensation of the continuity residual added since time 0
    /// (negative where it removed): the blocks' sums merged in their order.
    pub(crate) fn continuity(&self) -> f64 {
        continuity_of(self.continuity.iter().copied())
    }
}

/// The slot of the first cell of each block of [`BLOCK`] cells of `plan`, then the end of the
/// slots: the voxel of a tissue cell, the voxels' count plus `n` for the node `n`.
fn block_slots(plan: &TransportPlan) -> Vec<usize> {
    let (voxels, tissue_cells, cells) = (plan.voxel_cell.len(), plan.tissue_cells, plan.cells());
    let blocks = cells.div_ceil(BLOCK);
    let mut slots = vec![0; blocks + 1];
    for (v, &c) in plan.voxel_cell.iter().enumerate() {
        if c != NONE && (c as usize).is_multiple_of(BLOCK) {
            slots[c as usize / BLOCK] = v;
        }
    }
    for (b, slot) in slots
        .iter_mut()
        .enumerate()
        .skip(tissue_cells.div_ceil(BLOCK))
    {
        *slot = voxels + (b * BLOCK).min(cells) - tissue_cells;
    }
    slots
}

/// The compensation's amount of the sums `blocks` of the blocks of cells, merged in their order:
/// the CPU's and a device's alike.
pub(crate) fn continuity_of(blocks: impl Iterator<Item = Neumaier>) -> f64 {
    let mut total = Neumaier::default();
    for block in blocks {
        total.merge(block);
    }
    total.value()
}
