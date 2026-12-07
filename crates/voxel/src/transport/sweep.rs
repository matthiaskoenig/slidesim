//! The implicit transport on the CPU, in double precision: first-order upwind backward Euler,
//! solved exactly by one sweep over the wavefronts of the plan's order ([`super::SweepOrder`]),
//! the diffusion explicit. It is the reference a device's sweep equals bit for bit in double.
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

use super::plan::TransportPlan;
use super::wells::row_tree_sum;
use crate::perfusion::BLOCK;
use crate::reduce::{Accumulator, Neumaier};

/// The cells of a wavefront a thread of the pool takes at once: a wavefront of at most this many
/// runs on the calling thread.
pub(crate) const CHUNK: usize = 64;

/// The lanes a block of [`BLOCK`] cells sums the compensation's amount of a step in: the width
/// of a device's warp, which sums a block (`kernels/sweep.cu`'s `book_continuity`, which the
/// engine compiles with this value and which asserts it is the warp's 32). The lane `j` sums the
/// block's cells `j` apart from its first by multiples of the lanes, in their order, and the
/// lanes' sums are merged in the order of the lanes: the CPU sums so too, so that a device's sum
/// in double equals it bit for bit.
pub(crate) const CONTINUITY_LANES: usize = 32;

const _: () = assert!(BLOCK.is_multiple_of(CONTINUITY_LANES));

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
    /// per block of [`BLOCK`] cells of the plan's order ([`super::SweepOrder::cells`]): each
    /// block's a compensated sum over the steps of the block's sum of the step
    /// ([`Sweep::book`]), so a device, whose slots hold the cells in that order, sums the blocks
    /// apart, a warp each.
    continuity: Vec<Neumaier>,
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
pub(crate) struct Rows {
    /// The in-flows of each row.
    q: Vec<f64>,
    /// The in-flows times their upwind values, of each row.
    adv: Vec<f64>,
}

/// The sums of the step of a cell: its in-flows `q_in`, their advected amounts `adv` and its
/// diffusion `dif`, each per second.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Sums {
    /// The in-flows, `sum q_f`.
    pub(crate) q_in: f64,
    /// The in-flows times their upwind values, `sum q_f v_f`.
    pub(crate) adv: f64,
    /// The diffusion, `sum D_f (w_f - u_c)`.
    pub(crate) dif: f64,
}

/// The sums of the step of the cell `c` of `plan` in the order of its row: `old` the value of a
/// cell at the step's start, `ahead` the new value of a cell upwind of it, `coefficient` what a
/// flow or a diffusive conductance is read as (itself in double; rounded to `float` as a device
/// in single holds it), `start` and `end` the boundaries' inflow at the step's start and end.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sums(
    plan: &TransportPlan,
    c: usize,
    old: impl Fn(usize) -> f64,
    ahead: impl Fn(usize) -> f64,
    coefficient: impl Fn(f64) -> f64,
    start: &[f64],
    end: &[f64],
    rows: &mut Rows,
) -> Sums {
    let uc = old(c);
    let (mut q_in, mut adv, mut dif) = (0.0, 0.0, 0.0);
    let (faces, bounds) = plan.row(c);
    for &f in faces {
        let face = &plan.faces[f as usize];
        let (up, down) = (face.up as usize, face.down as usize);
        if down == c && face.flow > 0.0 {
            let q = coefficient(face.flow);
            q_in += q;
            adv += q * ahead(up);
        }
        if face.diffusive > 0.0 {
            let other = if up == c { down } else { up };
            dif += coefficient(face.diffusive) * (old(other) - uc);
        }
    }
    if let Some(wells) = &plan.wells {
        if c < plan.tissue_cells {
            plan.well_links_of(c, |link, _| {
                if link.q > 0.0 {
                    let q = coefficient(link.q);
                    q_in += q;
                    adv += q * ahead(plan.other_cell(&link, false) as usize);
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
                        let q = coefficient(-link.q);
                        rows.q[row] += q;
                        rows.adv[row] += q * ahead(plan.other_cell(&link, true) as usize);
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
            let q = coefficient(face.flow);
            q_in += q;
            adv += q * end[b];
        }
        if face.diffusive > 0.0 {
            dif += coefficient(face.diffusive) * (start[b] - uc);
        }
    }
    Sums { q_in, adv, dif }
}

/// The new value in double of a cell of the value `uc` and the storage `storage` after the step
/// `h` with the sums `s`: `uc + h (adv + dif - q_in uc) / (S + h q_in)`, 0 below 0.
pub(crate) fn new_value(uc: f64, storage: f64, s: Sums, h: f64) -> f64 {
    let value = uc + h * (s.adv + s.dif - s.q_in * uc) / (storage + h * s.q_in);
    // Within the diffusion bound the new value is a convex combination of values at least
    // 0, which only the rounding of a value of exactly 0 takes below it, by a few ulp of the
    // cell's value (a sum of many terms up to 5 to 8): the floor removes that rounding, and a
    // value further below or NaN is a step above the bound or a broken plan, not to pass
    // silently.
    debug_assert!(
        value >= -8.0 * f64::EPSILON * uc,
        "the new value {value} from {uc} is below 0 beyond rounding"
    );
    if value < 0.0 { 0.0 } else { value }
}

impl Step<'_> {
    /// The new value of a cell of an earlier wavefront.
    fn ahead(&self, c: usize) -> f64 {
        f64::from_bits(self.next[c].load(Ordering::Relaxed))
    }

    /// The new value of the cell `c`, from the new values of the cells upwind of it.
    fn value(&self, c: usize, rows: &mut Rows) -> f64 {
        let s = sums(
            self.plan,
            c,
            |o| self.u[o],
            |u| self.ahead(u),
            |x| x,
            self.start,
            self.end,
            rows,
        );
        new_value(self.u[c], self.plan.storage[c], s, self.h)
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
    /// u_c'` over each block of [`BLOCK`] cells of the plan's order merged into the block's sum
    /// over the steps; then the new values become the cells'. A block's sum of the step is that
    /// of a device's warp: in [`CONTINUITY_LANES`] lanes, the lane `j` a compensated sum of the
    /// block's cells `j` apart from its first by multiples of the lanes, in their order, and the
    /// lanes' sums merged in the order of the lanes.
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
        let (d, next) = (&plan.continuity, &self.next);
        (plan.order.cells().par_chunks(BLOCK))
            .zip(self.continuity.par_iter_mut())
            .for_each(|(cells, total)| {
                let mut lanes = [Neumaier::default(); CONTINUITY_LANES];
                for (i, &c) in cells.iter().enumerate() {
                    let c = c as usize;
                    let value = f64::from_bits(next[c].load(Ordering::Relaxed));
                    lanes[i % CONTINUITY_LANES].add(h * d[c] * value);
                }
                let mut sum = Neumaier::default();
                for lane in lanes {
                    sum.merge(lane);
                }
                total.merge(sum);
            });
        (self.u.par_iter_mut())
            .zip(next.par_iter())
            .for_each(|(u, next)| *u = f64::from_bits(next.load(Ordering::Relaxed)));
    }

    /// The amounts in mM um^3 of the tissue's blood and of the lumen, `sum_c S_c u_c`: per block
    /// of [`BLOCK`] cells of the plan's order a compensated sum of each in that order, the
    /// blocks' sums merged in their order, as a device whose slots hold the cells in that order
    /// sums them.
    pub(crate) fn amounts(&self, plan: &TransportPlan) -> (f64, f64) {
        let tissue = plan.tissue_cells;
        let blocks: Vec<[Neumaier; 2]> = (plan.order.cells().par_chunks(BLOCK))
            .map(|cells| {
                let mut sums = [Neumaier::default(); 2];
                for &c in cells {
                    let c = c as usize;
                    sums[usize::from(c >= tissue)].add(plan.storage[c] * self.u[c]);
                }
                sums
            })
            .collect();
        let blood = merged(blocks.iter().map(|b| b[0]));
        let lumen = merged(blocks.iter().map(|b| b[1]));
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
        merged(self.continuity.iter().copied())
    }
}

/// The value of the sums `blocks` of the blocks of cells merged in their order: the
/// compensation's amount and the amounts, the CPU's and a device's alike.
pub(crate) fn merged(blocks: impl Iterator<Item = Neumaier>) -> f64 {
    let mut total = Neumaier::default();
    for block in blocks {
        total.merge(block);
    }
    total.value()
}
