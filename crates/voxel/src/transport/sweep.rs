//! The implicit transport on the CPU, in double precision: first-order upwind backward Euler,
//! solved exactly by one sweep over the wavefronts of the plan's order ([`super::SweepOrder`]),
//! the diffusion explicit. It is the reference a device's sweep equals bit for bit in double.
//!
//! A step of `dt` from `t` gives each cell `c` of storage `S_c` its value
//!
//! ```text
//! u_c' = u_c + dt (adv + dif - q_out u_c) / (S_c + dt q_out),   0 where that is below 0
//! q_in  = sum over the in-flows of q_f
//! q_out = q_in + Q_c   (q_in itself without a volume source)
//! adv   = sum over the in-flows of q_f v_f,    v_f = u_up' (a boundary's inflow at t + dt)
//! dif   = sum over the diffusive faces of D_f (w_f - u_c),   w_f = u_nb (a bead's inflow at t)
//! ```
//!
//! the solution of `S_c (u_c' - u_c) = dt sum_in q_f v_f - dt q_out u_c' + dt dif`: the
//! in-flows of a cell come from cells of earlier wavefronts, whose new values the sweep has, and
//! the out-flows, which carry the cell's new value, are balanced by its in-flows, its volume
//! source `Q_c` ([`TransportPlan::source`]: agent-free water, which dilutes the cell where it
//! enters and concentrates it where it leaves) and its continuity residual `d_c` (R19,
//! [`TransportPlan::continuity`], net of the source), which the cell drops at `u_c'`: the amount
//! `dt d_c u_c'` is added to the compensation's. Without a source the step computes `q_in` where
//! it has `q_out`, the same operations and bits. The form of the update (an increment of the
//! value) keeps a value whose cell exchanges nothing bit for bit, and a constant field constant
//! where nothing has a source. A tissue cell's sums start from its in-flows from its well links,
//! summed from 0 in the order of the wells ("links first"), then run in the order of its row: its
//! tissue faces towards -z, -y, -x, +x, +y, +z, its boundary faces. A node's run over its edges
//! ascending, then its wells in their order, then its roots, each
//! well's terms in the shape of every ball sum ([`crate::wells::ball_sum`]): per segment of each
//! row of its ball's box between the grid's multiples of 16 along x, the segments' sums along the
//! row and the rows' sums (along x, by y and then z) combined in the fixed tree of
//! [`tree_combine`], the shape a device, or the cards holding parts of the ball, sum a node's
//! ball in. The parts of a partition ([`super::parts`]) step their cells with the same sums
//! ([`sums_in`]) and update ([`new_value`]), a cell's volume source included.
//!
//! Where the plan takes the trees apart ([`super::TreesApart`]) a step sweeps the inflow trees'
//! nodes, then sums each tissue cell's in-flows from its well links in a pass of their own
//! ([`links_before`]), sweeps the tissue starting from them, then sums each draining well's
//! in-flows from its ball ([`balls_after`]) and sweeps the draining trees' nodes with them: the
//! same operations in the same order as the one chain, so the same bits.
//! In single precision a device carries the rounding of each new value as a remainder (R26),
//! `(S_c + dt q_out) (u_c'' - u_c')` of its value `u_c''` in double, into the cell's next step; in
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
//! written by two threads and no value depends on the threads. A block takes each part of its
//! cells' rows over all its cells before the next: the faces ([`face_sums`]), the well links
//! ([`well_sums`]), then the boundary faces ([`boundary_sums`]) and the new values; each cell's
//! sums still run in its row's order, as [`sums_in`] takes them for one cell.
//!
//! A part of a partition sweeps its cells with the same step ([`sweep_fronts`],
//! [`super::parts`]): the new values of the cells of other parts upwind of its own stand where
//! its own cells' do, as received, and a node's ball segments of other parts' voxels are their
//! sums received ([`Segments`]).

use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use super::plan::{BoundaryFace, TransportPlan};
use crate::perfusion::BLOCK;
use crate::reduce::{
    Accumulator, Neumaier, Plain, brick_count, brick_sum, chunk_sum, chunks, tree_combine,
};
use crate::wells::BallSum;

/// The cells of a wavefront a thread of the pool takes at once: a wavefront of at most this many
/// runs on the calling thread.
pub(crate) const CELLS_PER_TASK: usize = 64;

// The cells of a block that are due are the bits of a `u64` ([`sweep_fronts`]).
const _: () = assert!(CELLS_PER_TASK <= u64::BITS as usize);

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
    /// Whether the sweep takes the trees apart from the tissue ([`Sweep::apart`]), else the one
    /// chain.
    apart: bool,
    /// With the trees apart ([`TransportPlan::trees_apart`]) the in-flows `[q, q u']` of each
    /// tissue cell from the nodes of its well links, summed in the pass before the tissue
    /// ([`links_before`]); empty with the trees in the chain or without wells.
    links: Vec<[f64; 2]>,
    /// With the trees apart the in-flows `[q, q u']` of each well's node from its ball, those of
    /// the draining trees' wells summed in the pass after the tissue ([`balls_after`]); empty
    /// with the trees in the chain or without wells.
    balls: Vec<[f64; 2]>,
    /// Whether each well's node is of a draining tree, whose ball the pass after the tissue sums
    /// ([`super::order::phase_of`]); empty where `balls` is.
    draining: Vec<bool>,
}

/// Where the sums of a cell's well links come from: a tissue cell's in-flows from its nodes
/// summed by the cell itself or in the pass before the tissue ([`LinkSums::links`]), a node's
/// in-flows from its ball summed by the node itself or in the pass after the tissue
/// ([`LinkSums::ball`]); a node summing its ball takes the sums of the segments of its rows
/// ([`in_flow_segments`]): a segment of the sweep's own voxels summed from its links, one of
/// another part's voxels the sum that part sent.
pub(crate) trait LinkSums: Sync {
    /// Whether the voxel `voxel` (its position in the whole grid) is the sweep's own.
    fn own(&self, voxel: u64) -> bool;

    /// The sums `[q, q u']` received of the `k`-th segment of the well `well`'s ball whose links
    /// flow into its node, a segment of another part's voxels.
    fn received(&self, well: usize, k: usize) -> [f64; 2];

    /// The in-flows of the tissue cell `c` from the nodes of its well links summed in the pass
    /// before the tissue ([`link_in_flow`]); `None` where the cell sums them itself.
    fn links(&self, _c: usize) -> Option<[f64; 2]> {
        None
    }

    /// The in-flows of the node of the well `w` from its ball summed in the pass after the tissue
    /// ([`ball_in_flow`]); `None` where the node sums them itself.
    fn ball(&self, _w: usize) -> Option<[f64; 2]> {
        None
    }
}

/// The links of the sweep of the whole grid with the trees in the chain: every segment its own,
/// each cell summing its links itself.
pub(crate) struct Whole;

impl LinkSums for Whole {
    fn own(&self, _: u64) -> bool {
        true
    }

    fn received(&self, well: usize, k: usize) -> [f64; 2] {
        unreachable!("segment {k} of well {well}: the whole grid's are its own")
    }
}

/// The links of the sweep of the whole grid with the trees apart ([`super::TreesApart`]): the
/// tissue cells' in-flows from their nodes summed in the pass before the tissue, by tissue cell,
/// and the draining trees' nodes' in-flows from their balls in the pass after it, by well.
pub(crate) struct Summed<'a> {
    /// The sums `[q, q u']` of each tissue cell's in-flows from its nodes ([`link_in_flow`]);
    /// empty where the plan has no wells.
    pub(crate) links: &'a [[f64; 2]],
    /// The sums `[q, q u']` of each well's in-flows from its ball into its node
    /// ([`ball_in_flow`]), those of the draining trees' wells alone summed.
    pub(crate) balls: &'a [[f64; 2]],
}

impl LinkSums for Summed<'_> {
    fn own(&self, _: u64) -> bool {
        true
    }

    fn received(&self, well: usize, k: usize) -> [f64; 2] {
        unreachable!("segment {k} of well {well}: the whole grid's are its own")
    }

    fn links(&self, c: usize) -> Option<[f64; 2]> {
        Some(self.links[c])
    }

    fn ball(&self, w: usize) -> Option<[f64; 2]> {
        Some(self.balls[w])
    }
}

/// A segment of a ball's row ([`crate::wells::segments`]) with a link flowing into the ball's
/// node ([`in_flow_segments`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct InFlowSegment {
    /// Its row in the ball's box.
    pub(crate) row: usize,
    /// Its segment, the grid's x over [`crate::partition::ALIGN`].
    pub(crate) segment: usize,
    /// The voxel of its first link flowing into the node (its position in the whole grid).
    pub(crate) voxel: u64,
    /// Its place among the ball's segments with a link flowing into the node, from 0.
    pub(crate) k: usize,
    /// Its sums `[q, q u']` over its links flowing into the node, each from `-0.0` in the order
    /// of the voxels; `None` for a segment not the sweep's own, whose values it does not read.
    pub(crate) sums: Option<[f64; 2]>,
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

/// The sums of the step of a cell: its out-flows `q_out` (its in-flows and its volume source),
/// the in-flows' advected amounts `adv` and its diffusion `dif`, each per second.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Sums {
    /// The out-flows, `q_out = sum q_f + Q_c`: the in-flows and the cell's volume source
    /// ([`TransportPlan::source`]); without a source the in-flows alone, the same operations
    /// and bits.
    pub(crate) q_out: f64,
    /// The in-flows times their upwind values, `sum q_f v_f`.
    pub(crate) adv: f64,
    /// The diffusion, `sum D_f (w_f - u_c)`.
    pub(crate) dif: f64,
}

/// The sums of the step of the cell `c` of `plan` in their order: `old` the value of a cell at the
/// step's start, `ahead` the new value of a cell upwind of it, `coefficient` what a flow or a
/// diffusive conductance is read as (itself in double; rounded to `float` as a device in single
/// holds it), `start` and `end` the boundaries' inflow at the step's start and end, the links of
/// `sums`: a tissue cell's in-flows from its nodes summed first
/// ([`link_in_flow`], or as `sums` holds them, [`LinkSums::links`]), then its faces
/// ([`face_sums`]) and its boundary faces ([`boundary_sums`]); a node's faces, then its in-flows
/// from its ball ([`ball_sums`]: per segment of the ball's rows, the segments `sums` holds as its
/// own from their links, the others' sums as received, each segment's sums added to its row's as
/// one term, `-0.0 + s` is `s`, the shape of every ball sum; or as `sums` holds them,
/// [`LinkSums::ball`]), then its roots.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sums_in(
    plan: &TransportPlan,
    c: usize,
    old: impl Fn(usize) -> f64,
    ahead: impl Fn(usize) -> f64,
    coefficient: impl Fn(f64) -> f64,
    start: &[f64],
    end: &[f64],
    rows: &mut Rows,
    sums: &impl LinkSums,
) -> Sums {
    let links = tissue_links(plan, c, &ahead, &coefficient, sums);
    let mut partial = face_sums(plan, c, links, &old, &ahead, &coefficient);
    ball_sums(plan, c, &ahead, &coefficient, rows, sums, &mut partial);
    boundary_sums(plan, c, &coefficient, start, end, partial)
}

/// The in-flows of the cell `c` from the nodes of its well links, `[q, q u']`: a tissue cell's as
/// `sums` holds them ([`LinkSums::links`]) or summed here ([`link_in_flow`]); `[0, 0]` for a
/// node, whose links are its ball's ([`ball_sums`]).
#[inline]
pub(crate) fn tissue_links(
    plan: &TransportPlan,
    c: usize,
    ahead: &impl Fn(usize) -> f64,
    coefficient: &impl Fn(f64) -> f64,
    sums: &impl LinkSums,
) -> [f64; 2] {
    // A node's links are its ball's; without wells there are none (and no pass summed them).
    if c >= plan.tissue_cells || plan.wells.is_none() {
        return [0.0, 0.0];
    }
    sums.links(c)
        .unwrap_or_else(|| link_in_flow(plan, c, ahead, coefficient))
}

/// The in-flows of the tissue cell `c` from the nodes of its well links and their advected
/// amounts, `[sum q, sum q u']` with `u'` the node's new value `ahead`, each from 0 in the order of
/// the wells: the first sums of the cell's step (links first), which the sweep with the trees
/// apart takes in a pass before the tissue, the nodes they come from swept by then
/// ([`super::TreesApart`]). `[0, 0]` without wells or links into the cell.
#[inline(never)]
pub(crate) fn link_in_flow(
    plan: &TransportPlan,
    c: usize,
    ahead: &impl Fn(usize) -> f64,
    coefficient: &impl Fn(f64) -> f64,
) -> [f64; 2] {
    let (mut q_in, mut adv) = (0.0, 0.0);
    plan.well_links_of(c, |link, _| {
        if link.q > 0.0 {
            let q = coefficient(link.q);
            q_in += q;
            adv += q * ahead(plan.other_cell(&link, false) as usize);
        }
    });
    [q_in, adv]
}

/// The sums of a cell's row taken so far, its value at the step's start and where its boundary
/// faces sit in its row ([`TransportPlan::links`]).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Partial {
    /// The in-flows so far.
    q_in: f64,
    /// The in-flows times their upwind values so far.
    adv: f64,
    /// The diffusion so far.
    dif: f64,
    /// The cell's value at the step's start.
    uc: f64,
    /// The first of the cell's boundary faces in [`TransportPlan::links`].
    bounds: usize,
    /// The end of the cell's row in [`TransportPlan::links`].
    row_end: usize,
}

/// The sums over the tissue faces and edges of the cell `c` after its in-flows from its well
/// links' nodes `links` (`[q, q u']`, [`tissue_links`]), the sums of its row before its boundary
/// faces ([`sums_in`]).
#[inline]
pub(crate) fn face_sums(
    plan: &TransportPlan,
    c: usize,
    links: [f64; 2],
    old: &impl Fn(usize) -> f64,
    ahead: &impl Fn(usize) -> f64,
    coefficient: &impl Fn(f64) -> f64,
) -> Partial {
    let uc = old(c);
    let (from, to) = (plan.offsets[c], plan.offsets[c + 1]);
    let n_faces = plan.faces.len() as u32;
    let [mut q_in, mut adv] = links;
    let mut dif = 0.0;
    let mut at = from;
    for &f in &plan.links[from..to] {
        if f >= n_faces {
            break;
        }
        at += 1;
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
    Partial {
        q_in,
        adv,
        dif,
        uc,
        bounds: at,
        row_end: to,
    }
}

/// Adds the in-flows of the node `c` from the balls of its wells to `partial`, after its faces
/// ([`sums_in`]): over its wells in their order, each well's as `sums` holds it
/// ([`LinkSums::ball`]) or summed here ([`ball_in_flow`]); nothing for a tissue cell, whose links
/// come first ([`tissue_links`]).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ball_sums(
    plan: &TransportPlan,
    c: usize,
    ahead: &impl Fn(usize) -> f64,
    coefficient: &impl Fn(f64) -> f64,
    rows: &mut Rows,
    sums: &impl LinkSums,
    partial: &mut Partial,
) {
    let Some(wells) = &plan.wells else {
        return;
    };
    if c < plan.tissue_cells {
        return;
    }
    for &w in wells.wells_of_node(c - plan.tissue_cells) {
        let w = w as usize;
        let [q, qu] =
            (sums.ball(w)).unwrap_or_else(|| ball_in_flow(plan, w, ahead, coefficient, rows, sums));
        partial.q_in += q;
        partial.adv += qu;
    }
}

/// The in-flows into the node of the well `w` from its ball and their advected amounts, `[sum q,
/// sum q u']` with `u'` the new value `ahead` of the link's voxel, in the shape of every ball sum:
/// per segment of the ball's rows ([`in_flow_segments`]), the segments `sums` holds as its own
/// summed from their links, the others' as received, the segments' sums combined per row and the
/// rows in the fixed tree ([`crate::wells::ball_sum`]). The sweep with the trees apart takes it
/// for the draining trees' wells in a pass after the tissue ([`super::TreesApart`]).
pub(crate) fn ball_in_flow(
    plan: &TransportPlan,
    w: usize,
    ahead: &impl Fn(usize) -> f64,
    coefficient: &impl Fn(f64) -> f64,
    rows: &mut Rows,
    sums: &impl LinkSums,
) -> [f64; 2] {
    let Some(wells) = &plan.wells else {
        return [0.0, 0.0];
    };
    let n = wells.box_rows(w);
    rows.q.start(n);
    rows.adv.start(n);
    let own = |v: u64| sums.own(v);
    in_flow_segments(plan, w, own, coefficient, ahead, |s| {
        let [q, qu] = s.sums.unwrap_or_else(|| sums.received(w, s.k));
        rows.q.add(s.row, s.segment, q);
        rows.adv.add(s.row, s.segment, qu);
    });
    [rows.q.finish(), rows.adv.finish()]
}

/// The sums of the cell `c` from `partial` and its boundary faces, the last part of its row
/// ([`sums_in`]), and its volume source.
#[inline]
pub(crate) fn boundary_sums(
    plan: &TransportPlan,
    c: usize,
    coefficient: &impl Fn(f64) -> f64,
    start: &[f64],
    end: &[f64],
    partial: Partial,
) -> Sums {
    let Partial {
        mut q_in,
        mut adv,
        mut dif,
        uc,
        bounds,
        row_end,
    } = partial;
    let n_faces = plan.faces.len();
    for &f in &plan.links[bounds..row_end] {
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
    // The out-flows carry the in-flows and the cell's volume source, read as the flows are.
    let q_out = match plan.source.get(c) {
        Some(&source) => q_in + coefficient(source),
        None => q_in,
    };
    Sums { q_out, adv, dif }
}

/// Calls `each` with each segment of the rows of the well `w`'s ball ([`crate::wells::segments`])
/// with a link flowing into its node (`q < 0`), in the order of the box's voxels, and for a
/// segment of the voxels `own` holds its sums over those links: `q = coefficient(-q_link)` and `q
/// u'` with `u'` the new value `ahead` of the link's voxel, each from `-0.0` in the order of the
/// voxels. A segment lies in one part of any partition (the cuts sit at multiples of its edge),
/// and the voxels of a segment not its own are not read.
pub(crate) fn in_flow_segments(
    plan: &TransportPlan,
    w: usize,
    own: impl Fn(u64) -> bool,
    coefficient: impl Fn(f64) -> f64,
    ahead: impl Fn(usize) -> f64,
    mut each: impl FnMut(InFlowSegment),
) {
    let Some(wells) = &plan.wells else {
        return;
    };
    let mut open: Option<InFlowSegment> = None;
    let mut k = 0;
    wells.of_well_in_segments(w, &plan.fractions, |row, segment, link| {
        if link.q >= 0.0 || link.q.is_nan() {
            return;
        }
        let at = open.as_ref().map(|s| (s.row, s.segment));
        if at != Some((row, segment)) {
            if let Some(done) = open.take() {
                each(done);
                k += 1;
            }
            open = Some(InFlowSegment {
                row,
                segment,
                voxel: link.voxel,
                k,
                sums: own(link.voxel).then_some([-0.0, -0.0]),
            });
        }
        if let Some([q, qu]) = open.as_mut().and_then(|s| s.sums.as_mut()) {
            let flow = coefficient(-link.q);
            *q += flow;
            *qu += flow * ahead(plan.other_cell(&link, true) as usize);
        }
    });
    if let Some(done) = open {
        each(done);
    }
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
            wells.of_well_in_segments(w as usize, &plan.fractions, |row, segment, link| {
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
/// `h` with the sums `s`: `uc + h (adv + dif - q_out uc) / (S + h q_out)`, 0 below 0.
pub(crate) fn new_value(uc: f64, storage: f64, s: Sums, h: f64) -> f64 {
    let value = uc + h * (s.adv + s.dif - s.q_out * uc) / (storage + h * s.q_out);
    // Within the diffusion bound the new value is a convex combination of values at least
    // 0, scaled by `(S + h q_in) / (S + h q_out) > 0` where the cell has a source
    // ([`TransportPlan::with_step`] keeps the denominator above 0), which only the rounding
    // of a value of exactly 0 takes below it, by a few ulp of the cell's value (a sum of many
    // terms up to 5 to 8): the floor removes that rounding, and a value further below or NaN
    // is a step above the bound or a broken plan, not to pass silently.
    debug_assert!(
        value >= -8.0 * f64::EPSILON * uc,
        "the new value {value} from {uc} is below 0 beyond rounding"
    );
    if value < 0.0 { 0.0 } else { value }
}

/// Which cells of its wavefronts a sweep computes, and what it hears of a new value that changed
/// ([`sweep_fronts`]).
pub(crate) trait Visit: Sync {
    /// Whether the sweep tells [`Visit::changed`] of the new values that differ in their bits
    /// from the ones before.
    const TRACKS: bool;

    /// Whether the sweep computes the cell `c`.
    fn due(&self, c: usize) -> bool;

    /// The new value of the cell `c` differs in its bits from the one before.
    fn changed(&self, c: usize);
}

/// Every cell computed, nothing told: the sweep of a step.
pub(crate) struct Every;

impl Visit for Every {
    const TRACKS: bool = false;

    fn due(&self, _: usize) -> bool {
        true
    }

    fn changed(&self, _: usize) {}
}

/// Sweeps the cells of `plan` in the wavefronts `fronts`, one after the other, from the values
/// `u` at the step's start, writing each new value to `next`: the step of `h` s with the
/// boundaries' inflow `start` and `end` at its start and its end, the links' sums from `sums`, of
/// the cells `visit` takes as due. The cells of a wavefront run in blocks of [`CELLS_PER_TASK`]
/// on the threads of the rayon pool it is called in.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sweep_fronts<'a, V: Visit>(
    plan: &TransportPlan,
    u: &[f64],
    next: &[AtomicU64],
    h: f64,
    start: &[f64],
    end: &[f64],
    sums: &impl LinkSums,
    visit: &V,
    fronts: impl Iterator<Item = &'a [u32]>,
) {
    for cells in fronts {
        let run = |rows: &mut Rows, cells: &[u32]| {
            // Each part of the cells' sums ([`sums_in`]) over the whole block before the next:
            // the tissue cells' links (none in the beads mode or summed before), the faces, the
            // nodes' balls, then the boundary faces and the new values. The cells of a wavefront
            // read no new value of one another (a cell's upwind cells lie in earlier wavefronts,
            // [`super::SweepOrder`]), so each cell's sums run in their order, the bits of
            // [`sums_in`]. Each loop stays small and its own: the faces' loop, the hot one, is no
            // longer shaped by the well links' code around it, which took the CPU sweep 3 to 7 %
            // slower on set 10 at 400 um. Which cells are due is taken once, before any new value
            // of the block is written, and holds for every part.
            let mut partials = [Partial::default(); CELLS_PER_TASK];
            let partials = &mut partials[..cells.len()];
            let mut links = [[0.0f64; 2]; CELLS_PER_TASK];
            let links = &mut links[..cells.len()];
            let old = |o: usize| u[o];
            let ahead = |c: usize| f64::from_bits(next[c].load(Ordering::Relaxed));
            let coefficient = |x: f64| x;
            let mut due = 0u64;
            for (i, &c) in cells.iter().enumerate() {
                if visit.due(c as usize) {
                    due |= 1 << i;
                }
            }
            let is_due = |i: usize| due & (1 << i) != 0;
            if plan.wells.is_some() {
                for (i, (&c, link)) in cells.iter().zip(links.iter_mut()).enumerate() {
                    if is_due(i) {
                        *link = tissue_links(plan, c as usize, &ahead, &coefficient, sums);
                    }
                }
            }
            for (i, ((&c, partial), &link)) in cells
                .iter()
                .zip(partials.iter_mut())
                .zip(&*links)
                .enumerate()
            {
                if is_due(i) {
                    *partial = face_sums(plan, c as usize, link, &old, &ahead, &coefficient);
                }
            }
            if plan.wells.is_some() {
                for (i, (&c, partial)) in cells.iter().zip(partials.iter_mut()).enumerate() {
                    if is_due(i) {
                        let c = c as usize;
                        ball_sums(plan, c, &ahead, &coefficient, rows, sums, partial);
                    }
                }
            }
            for (i, (&c, &partial)) in cells.iter().zip(partials.iter()).enumerate() {
                if !is_due(i) {
                    continue;
                }
                let c = c as usize;
                let s = boundary_sums(plan, c, &coefficient, start, end, partial);
                let value = new_value(partial.uc, plan.storage[c], s, h).to_bits();
                // A cell's new value is written by the one thread computing it.
                if V::TRACKS && next[c].load(Ordering::Relaxed) != value {
                    next[c].store(value, Ordering::Relaxed);
                    visit.changed(c);
                } else {
                    next[c].store(value, Ordering::Relaxed);
                }
            }
        };
        if cells.len() <= CELLS_PER_TASK {
            run(&mut Rows::default(), cells);
        } else {
            cells
                .par_chunks(CELLS_PER_TASK)
                .for_each_init(Rows::default, run);
        }
    }
}

/// The pass before the tissue of a sweep with the trees apart: the in-flows of each tissue cell of
/// `plan` that `due` takes from the nodes of its well links ([`link_in_flow`]) into `links`, the
/// nodes' new values in `next` (the inflow trees', swept by then), on the threads of the rayon
/// pool.
pub(crate) fn links_before(
    plan: &TransportPlan,
    next: &[AtomicU64],
    due: impl Fn(usize) -> bool + Sync,
    links: &mut [[f64; 2]],
) {
    let ahead = |c: usize| f64::from_bits(next[c].load(Ordering::Relaxed));
    (links.par_chunks_mut(BLOCK).enumerate()).for_each(|(b, block)| {
        for (i, link) in block.iter_mut().enumerate() {
            let c = b * BLOCK + i;
            if due(c) {
                *link = link_in_flow(plan, c, &ahead, &|x| x);
            }
        }
    });
}

/// The pass after the tissue of a sweep with the trees apart: the in-flows into the node of each
/// well of `plan` that `due` takes from its ball ([`ball_in_flow`]) into `balls`, the voxels' new
/// values in `next` (the tissue's, swept by then), every segment its own, on the threads of the
/// rayon pool.
pub(crate) fn balls_after(
    plan: &TransportPlan,
    next: &[AtomicU64],
    due: impl Fn(usize) -> bool + Sync,
    balls: &mut [[f64; 2]],
) {
    let ahead = |c: usize| f64::from_bits(next[c].load(Ordering::Relaxed));
    (balls.par_iter_mut().enumerate())
        .filter(|(w, _)| due(*w))
        .for_each_init(Rows::default, |rows, (w, ball)| {
            *ball = ball_in_flow(plan, w, &ahead, &|x| x, rows, &Whole);
        });
}

/// Books the step of `h` s of the boundary face `face` into its sums over the steps `inflow` and
/// `outflow`, with the values `u` at the step's start, the new values `new` and the boundaries'
/// inflow `start` and `end` at the step's start and end: blood entering carries `h q c_in(t +
/// h)` in, blood leaving `h |q| u_c'` out, and the diffusion `h D (c_in(t) - u_c)` counts as
/// inflow where it is positive, as outflow where it is negative.
#[allow(clippy::too_many_arguments)]
pub(crate) fn book_face(
    face: &BoundaryFace,
    u: &[f64],
    new: impl Fn(usize) -> f64,
    h: f64,
    start: &[f64],
    end: &[f64],
    inflow: &mut Neumaier,
    outflow: &mut Neumaier,
) {
    let (c, b) = (face.cell as usize, face.boundary as usize);
    if face.flow > 0.0 {
        inflow.add(h * (face.flow * end[b]));
    } else if face.flow < 0.0 {
        outflow.add(h * (-face.flow * new(c)));
    }
    if face.diffusive > 0.0 {
        let amount = h * (face.diffusive * (start[b] - u[c]));
        if amount >= 0.0 {
            inflow.add(amount);
        } else {
            outflow.add(-amount);
        }
    }
}

/// The compensation's sum of the step of `h` s over the tissue cells of the brick `brick` of
/// `plan`'s grid, `sum_c h d_c u_c'` with the new values `new`, in the shape of
/// [`crate::reduce`].
///
/// Every voxel of the brick is visited, the empty ones included: the bricks' shape is the
/// voxels' (a lane takes every 32nd voxel of its brick, a cell or not), which is what keeps the
/// sum the same however a partition cuts the grid. A list of each brick's cells in that order
/// would skip the empty voxels at 4 bytes per cell; the map of the voxels' cells, which the plan
/// holds anyway, costs nothing more.
pub(crate) fn brick_continuity(
    plan: &TransportPlan,
    brick: u64,
    h: f64,
    new: impl Fn(usize) -> f64,
) -> Neumaier {
    let d = &plan.continuity;
    brick_sum(plan.dims, brick, |v| {
        plan.cell_of_voxel(v as usize).map(|c| h * d[c] * new(c))
    })
}

/// The compensation's sum of the step of `h` s over the nodes of the chunk `k` of 4096 nodes of
/// `plan`, `sum_n h d_n u_n'` with the new values `new`, in the shape of [`crate::reduce`].
pub(crate) fn chunk_continuity(
    plan: &TransportPlan,
    k: usize,
    h: f64,
    new: impl Fn(usize) -> f64,
) -> Neumaier {
    let (d, tissue) = (&plan.continuity, plan.tissue_cells);
    chunk_sum(nodes(plan), k, |n| h * d[tissue + n] * new(tissue + n))
}

impl Sweep {
    /// The state of `plan` at its initial concentration, its sweep the one chain
    /// ([`TransportPlan::order`]), the links on it.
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
            apart: false,
            links: Vec::new(),
            balls: Vec::new(),
            draining: Vec::new(),
        }
    }

    /// The state of `plan` at its initial concentration for its sweep with the trees apart
    /// ([`TransportPlan::trees_apart`]), with room for the in-flows the passes before and after
    /// the tissue sum.
    ///
    /// # Panics
    ///
    /// Where `plan` has no order with the trees apart.
    pub(crate) fn apart(plan: &TransportPlan) -> Sweep {
        assert!(
            plan.trees_apart().is_some(),
            "the plan sweeps the trees apart"
        );
        let mut sweep = Sweep::new(plan);
        sweep.apart = true;
        if let Some(wells) = &plan.wells {
            let n = wells.wells.wells().len();
            sweep.links = vec![[0.0; 2]; plan.tissue_cells];
            sweep.balls = vec![[0.0; 2]; n];
            sweep.draining = (wells.wells.wells().iter())
                .map(|well| {
                    super::order::phase_of(plan, plan.tissue_cells + well.node as usize) == 2
                })
                .collect();
        }
        sweep
    }

    /// One step from `t` by `h` s: the sweep over the wavefronts, then the boundary faces'
    /// amounts and the compensation's, and the new values. With the trees apart
    /// ([`Sweep::apart`]) the inflow trees' nodes first, the pass before the tissue
    /// ([`links_before`]), the tissue without its links, the pass after it ([`balls_after`]) and
    /// the draining trees' nodes; else the plan's one chain ([`TransportPlan::order`]), the links
    /// on it. The two give the same bits.
    pub(crate) fn step(&mut self, plan: &TransportPlan, t: f64, h: f64) {
        let inflow_at =
            |t: f64| -> Vec<f64> { plan.boundaries.iter().map(|b| b.inflow.at(t)).collect() };
        let (start, end) = (inflow_at(t), inflow_at(t + h));
        let (u, next) = (&self.u, &self.next);
        match plan.trees_apart().filter(|_| self.apart) {
            Some(order) => {
                let fronts = |r| order.fronts(r);
                let inflow = fronts(order.inflow_fronts());
                sweep_fronts(plan, u, next, h, &start, &end, &Whole, &Every, inflow);
                links_before(plan, next, |_| true, &mut self.links);
                let summed = Summed {
                    links: &self.links,
                    balls: &self.balls,
                };
                let tissue = fronts(order.tissue_fronts());
                sweep_fronts(plan, u, next, h, &start, &end, &summed, &Every, tissue);
                let draining = &self.draining;
                balls_after(plan, next, |w| draining[w], &mut self.balls);
                let summed = Summed {
                    links: &self.links,
                    balls: &self.balls,
                };
                let draining = fronts(order.draining_fronts());
                sweep_fronts(plan, u, next, h, &start, &end, &summed, &Every, draining);
            }
            None => {
                let order = &plan.order;
                let fronts = (0..order.depth()).map(|d| order.wavefront(d));
                sweep_fronts(plan, u, next, h, &start, &end, &Whole, &Every, fronts);
            }
        }
        self.book(plan, h, &start, &end);
    }

    /// Whether the sweep takes the trees apart from the tissue ([`Sweep::apart`]).
    pub(crate) fn is_apart(&self) -> bool {
        self.apart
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
                    book_face(face, u, new, h, start, end, i, o);
                }
            });
        let (bricks, chunks) = self.continuity.split_at_mut(grid_bricks(plan));
        (bricks.par_iter_mut().enumerate()).for_each(|(b, total)| {
            total.merge(brick_continuity(plan, b as u64, h, new));
        });
        (chunks.par_iter_mut().enumerate()).for_each(|(k, total)| {
            total.merge(chunk_continuity(plan, k, h, new));
        });
        (self.u.par_iter_mut())
            .zip(next.par_iter())
            .for_each(|(u, next)| *u = f64::from_bits(next.load(Ordering::Relaxed)));
    }

    /// The compensation's amount of each brick of the grid's tissue cells, then of each chunk of
    /// 4096 nodes, summed over the steps ([`Sweep::continuity`]).
    pub(crate) fn continuity_parts(&self) -> &[Neumaier] {
        &self.continuity
    }

    /// The amounts in mM um^3 that entered and left through each boundary since time 0
    /// ([`totals`]).
    pub(crate) fn totals(&self, plan: &TransportPlan) -> (Vec<f64>, Vec<f64>) {
        totals(plan, &self.face_order, &self.inflow, &self.outflow)
    }
}

/// The amounts in mM um^3 of the tissue's blood and of the lumen of the values `u` of `plan`'s
/// cells, `sum_c S_c u_c`: the tissue's per brick of the grid, the nodes' per chunk of 4096
/// nodes, each a compensated sum combined in the fixed tree ([`crate::reduce`]).
pub(crate) fn amounts(plan: &TransportPlan, u: &[f64]) -> (f64, f64) {
    let parts = amount_parts(plan, u);
    let (bricks, chunks) = parts.split_at(grid_bricks(plan));
    (tree_combine(bricks).value(), tree_combine(chunks).value())
}

/// The amounts `sum_c S_c u_c` of the values `u` of `plan`'s cells of each brick of the grid's
/// tissue cells, then of each chunk of 4096 nodes, each a compensated sum in the shape of
/// [`crate::reduce`], on the threads of the rayon pool.
pub(crate) fn amount_parts(plan: &TransportPlan, u: &[f64]) -> Vec<Neumaier> {
    let amount = |c: usize| plan.storage[c] * u[c];
    let (dims, tissue, nodes) = (plan.dims, plan.tissue_cells, nodes(plan));
    let bricks = (0..grid_bricks(plan) as u64)
        .into_par_iter()
        .map(|b| brick_sum(dims, b, |v| plan.cell_of_voxel(v as usize).map(amount)));
    let chunks = (0..chunks(nodes))
        .into_par_iter()
        .map(|k| chunk_sum(nodes, k, |n| amount(tissue + n)));
    bricks.chain(chunks).collect()
}

/// The amounts in mM um^3 that entered and left through each boundary of `plan` since time 0 of
/// the faces' sums `inflow` and `outflow`, each a compensated sum over its faces in the order of
/// their keys `order` ([`boundary_totals`]).
pub(crate) fn totals(
    plan: &TransportPlan,
    order: &[u32],
    inflow: &[Neumaier],
    outflow: &[Neumaier],
) -> (Vec<f64>, Vec<f64>) {
    let n = plan.boundaries.len();
    let of = |f: usize| plan.boundary_faces[f].boundary as usize;
    let inflow = boundary_totals(n, order, of, |f| inflow[f].value());
    let outflow = boundary_totals(n, order, of, |f| outflow[f].value());
    (inflow, outflow)
}

/// The amount in mM um^3 the compensation of the continuity residual added since time 0
/// (negative where it removed) of the sums of the bricks and then of the chunks `parts`, combined
/// in the fixed tree.
pub(crate) fn continuity(parts: &[Neumaier]) -> f64 {
    tree_combine(parts).value()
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
