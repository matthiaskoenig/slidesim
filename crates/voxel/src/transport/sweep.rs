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
//! are in the order of the wells; a node's over its wells in their order, each well's terms in
//! the shape of every ball sum ([`crate::wells::ball_sum`]): per segment of each row of its
//! ball's box between the grid's multiples of 16 along x, the segments' sums along the row and
//! the rows' sums (along x, by y and then z) combined in the fixed tree of [`tree_combine`], the
//! shape a device, or the cards holding parts of the ball, sum a node's ball in.
//! In single precision a device carries the rounding of each new value as a remainder (R26),
//! `(S_c + dt q_in) (u_c'' - u_c')` of its value `u_c''` in double, into the cell's next step; in
//! double there is none.
//!
//! The boundary faces' amounts are summed per face over the steps (R27): blood entering carries
//! `dt q c_in(t + dt)` in, blood leaving `dt |q| u_c'` out, and an arterial or portal bead link's
//! diffusion `dt D (c_in(t) - u_c)` counts as inflow where it is positive and as outflow where it
//! is negative. A boundary's totals sum its faces in the order of their keys
//! ([`TransportPlan::boundary_order`]).
//!
//! Every sum over the cells has a shape that does not depend on how the grid is cut
//! ([`crate::reduce`]): the tissue's per fixed brick of the grid, the nodes' per chunk of 4096
//! nodes, each combined in the fixed tree. The amounts are such sums of `S_c u_c`; the
//! compensation's amount is per brick and per chunk a compensated sum over the steps of the
//! step's sum of `dt d_c u_c'`, the bricks then the chunks combined in the fixed tree.
//!
//! The cells of a wavefront run in blocks on the threads of the rayon pool, each reading the
//! values at `t` and the new values of the earlier wavefronts and writing its own: no cell is
//! written by two threads and no value depends on the threads.

use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use super::plan::TransportPlan;
use crate::perfusion::BLOCK;
use crate::reduce::{
    Accumulator, Neumaier, Plain, brick_count, brick_sum, chunk_sum, chunks, tree_combine,
};
use crate::wells::BallSum;

/// The cells of a wavefront a thread of the pool takes at once: a wavefront of at most this many
/// runs on the calling thread.
pub(crate) const CHUNK: usize = 64;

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
    /// per brick of the grid and then per chunk of the nodes ([`crate::reduce`]): each a
    /// compensated sum over the steps of the brick's or the chunk's sum of the step
    /// ([`Sweep::book`]).
    continuity: Vec<Neumaier>,
    /// The boundary faces in the order of their keys, which the totals sum them in
    /// ([`TransportPlan::boundary_order`]).
    face_order: Vec<u32>,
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

/// The sums of a node's well links' terms over a ball's box in the shape of every ball sum
/// ([`crate::wells::ball_sum`]), reused from cell to cell.
#[derive(Debug, Default)]
pub(crate) struct Rows {
    /// The in-flows.
    q: BallSum,
    /// The in-flows times their upwind values.
    adv: BallSum,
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
                rows.q.start(n);
                rows.adv.start(n);
                wells.of_well_in_segments(w, tissue, |row, segment, link| {
                    if link.q < 0.0 {
                        let q = coefficient(-link.q);
                        rows.q.add(row, segment, q);
                        let upwind = ahead(plan.other_cell(&link, true) as usize);
                        rows.adv.add(row, segment, q * upwind);
                    }
                });
                q_in += rows.q.finish();
                adv += rows.adv.finish();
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

/// The sums of the in-flows into the node of each well of `plan` from its ball and of their
/// terms `q u'` (`u'` the upwind voxel's value in `next`, the cells' values after a step), per 32
/// rows of the well's box, as a CUDA device's tasks of the balls hold them after the step: each
/// row's in the shape of every ball sum (per segment its links from -0.0, its segments' sums from
/// -0.0), a chunk's rows in the tree of [`tree_combine`]; of the wells of the nodes that some
/// ball's link flows into, by well and chunk. For the tests
/// ([`super::Transport::ball_chunk_sums`]), in double.
pub(crate) fn ball_chunk_sums(plan: &TransportPlan, next: &[f64]) -> super::BallChunkSums {
    let Some(wells) = &plan.wells else {
        return Vec::new();
    };
    let nodes = plan.cells() - plan.tissue_cells;
    let mut all = Vec::new();
    for n in 0..nodes {
        let mut node = Vec::new();
        let mut flows_in = false;
        for &w in wells.wells_of_node(n) {
            let rows = wells.box_rows(w as usize);
            let mut q = vec![Plain(-0.0); rows];
            let mut adv = vec![Plain(-0.0); rows];
            // The open segment and its sums.
            let mut open: Option<(usize, usize)> = None;
            let (mut sq, mut sadv) = (-0.0, -0.0);
            wells.of_well_in_segments(w as usize, &plan.tissue, |row, segment, link| {
                if link.q < 0.0 {
                    if open != Some((row, segment)) {
                        if let Some((r, _)) = open {
                            q[r].0 += sq;
                            adv[r].0 += sadv;
                        }
                        (sq, sadv) = (-0.0, -0.0);
                        open = Some((row, segment));
                    }
                    let flow = -link.q;
                    sq += flow;
                    sadv += flow * next[plan.other_cell(&link, true) as usize];
                    flows_in = true;
                }
            });
            if let Some((r, _)) = open {
                q[r].0 += sq;
                adv[r].0 += sadv;
            }
            for (chunk, (q, adv)) in q.chunks(32).zip(adv.chunks(32)).enumerate() {
                let sums = [tree_combine(q).0, tree_combine(adv).0];
                node.push(((w, chunk as u32), sums));
            }
        }
        if flows_in {
            all.extend(node);
        }
    }
    all.sort_unstable_by_key(|(key, _)| *key);
    all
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
            continuity: vec![Neumaier::default(); grid_bricks(plan) + chunks(nodes(plan))],
            face_order: plan.boundary_order(),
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
    /// u_c'` of each brick of the grid and each chunk of the nodes merged into its sum over the
    /// steps; then the new values become the cells'.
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
        let term = |c: usize| h * d[c] * f64::from_bits(next[c].load(Ordering::Relaxed));
        let (dims, tissue) = (plan.dims, plan.tissue_cells);
        let (bricks, chunks) = self.continuity.split_at_mut(grid_bricks(plan));
        // Every voxel of the grid is visited each step, the empty ones included: the bricks'
        // shape is the voxels' (a lane takes every 32nd voxel of its brick, a cell or not), which
        // is what keeps the sum the same however a partition cuts the grid. A list of each
        // brick's cells in that order would skip the empty voxels at 4 bytes per cell; the map
        // of the voxels' cells, which the plan holds anyway, costs nothing more.
        (bricks.par_iter_mut().enumerate()).for_each(|(b, total)| {
            total.merge(brick_sum(dims, b as u64, |v| {
                plan.cell_of_voxel(v as usize).map(term)
            }));
        });
        let nodes = nodes(plan);
        (chunks.par_iter_mut().enumerate()).for_each(|(k, total)| {
            total.merge(chunk_sum(nodes, k, |n| term(tissue + n)));
        });
        (self.u.par_iter_mut())
            .zip(next.par_iter())
            .for_each(|(u, next)| *u = f64::from_bits(next.load(Ordering::Relaxed)));
    }

    /// The amounts in mM um^3 of the tissue's blood and of the lumen, `sum_c S_c u_c`: the
    /// tissue's per brick of the grid, the nodes' per chunk of 4096 nodes, each a compensated sum
    /// combined in the fixed tree ([`crate::reduce`]).
    pub(crate) fn amounts(&self, plan: &TransportPlan) -> (f64, f64) {
        let parts = self.amount_parts(plan);
        let (bricks, chunks) = parts.split_at(grid_bricks(plan));
        (tree_combine(bricks).value(), tree_combine(chunks).value())
    }

    /// The amounts `sum_c S_c u_c` of each brick of the grid's tissue cells, then of each chunk
    /// of 4096 nodes, each a compensated sum in the shape of [`crate::reduce`], on the threads of
    /// the rayon pool.
    pub(crate) fn amount_parts(&self, plan: &TransportPlan) -> Vec<Neumaier> {
        let amount = |c: usize| plan.storage[c] * self.u[c];
        let (dims, tissue, nodes) = (plan.dims, plan.tissue_cells, nodes(plan));
        let bricks = (0..grid_bricks(plan) as u64)
            .into_par_iter()
            .map(|b| brick_sum(dims, b, |v| plan.cell_of_voxel(v as usize).map(amount)));
        let chunks = (0..chunks(nodes))
            .into_par_iter()
            .map(|k| chunk_sum(nodes, k, |n| amount(tissue + n)));
        bricks.chain(chunks).collect()
    }

    /// The compensation's amount of each brick of the grid's tissue cells, then of each chunk of
    /// 4096 nodes, summed over the steps ([`Sweep::continuity`]).
    pub(crate) fn continuity_parts(&self) -> &[Neumaier] {
        &self.continuity
    }

    /// The amounts in mM um^3 that entered and left through each boundary since time 0, each a
    /// compensated sum over its faces in the order of their keys ([`boundary_totals`]).
    pub(crate) fn totals(&self, plan: &TransportPlan) -> (Vec<f64>, Vec<f64>) {
        let n = plan.boundaries.len();
        let of = |f: usize| plan.boundary_faces[f].boundary as usize;
        let inflow = boundary_totals(n, &self.face_order, of, |f| self.inflow[f].value());
        let outflow = boundary_totals(n, &self.face_order, of, |f| self.outflow[f].value());
        (inflow, outflow)
    }

    /// The amount in mM um^3 the compensation of the continuity residual added since time 0
    /// (negative where it removed): the bricks' and then the chunks' sums combined in the fixed
    /// tree.
    pub(crate) fn continuity(&self) -> f64 {
        tree_combine(&self.continuity).value()
    }
}

/// The bricks of the grid of `plan` ([`crate::reduce::bricks`]).
fn grid_bricks(plan: &TransportPlan) -> usize {
    brick_count(plan.dims)
}

/// The nodes of `plan`, the cells after its tissue cells.
fn nodes(plan: &TransportPlan) -> usize {
    plan.cells() - plan.tissue_cells
}

/// The totals of `n` boundaries: per boundary a compensated sum of the `amount` of its faces
/// (`boundary` of each face) in `order` ([`TransportPlan::boundary_order`]), the CPU's and a
/// device's alike.
pub(crate) fn boundary_totals(
    n: usize,
    order: &[u32],
    boundary: impl Fn(usize) -> usize,
    amount: impl Fn(usize) -> f64,
) -> Vec<f64> {
    let mut sums = vec![Neumaier::default(); n];
    for &f in order {
        let f = f as usize;
        sums[boundary(f)].add(amount(f));
    }
    sums.into_iter().map(Neumaier::value).collect()
}
