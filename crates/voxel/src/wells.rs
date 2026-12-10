//! The wells of the trees mode ([`Wells`]): each terminal node coupled to the tissue voxels of the
//! ball around its terminal point, kept by the balls' geometry alone.
//!
//! A link of a well, between its node and a voxel of its ball, is no record: its conductance
//! `G w / W` follows from the well's conductance `G` and the sum `W` of its weights, and the
//! voxel's weight `w`, the share of the voxel's samples inside the ball times its tissue fraction
//! ([`Well`]). What is kept per ball is its box of voxels, row by row (along x): where the voxels
//! with a sample inside start and end, where those with every sample inside start and end, and
//! the sample counts of the others, the voxels on the ball's surface, a byte each. A voxel finds
//! the balls that may reach it in a bin of a coarse grid over the box (`Bins`), which lists the
//! balls that reach it (not those whose boxes alone meet it) in their order. So a well's links
//! run over its ball in the order of the voxels, and a voxel's over its balls in the order of the
//! terminals: the orders the explicit links had, whose sums therefore keep their bits.
//!
//! Every sum over a ball's links (the perfusion's flows into the nodes and the magnitudes of the
//! couplings, the transport's in-flows of a node) has one shape, which does not depend on how a
//! partition of the grid cuts the ball ([`ball_sum`]):
//!
//! ```text
//! segment: its terms left to right, its first term first
//! row:     its segments' sums left to right, its first segment's first
//! ball:    the rows' sums by tree_combine (the rows along x of its box, by y then z)
//! ```
//!
//! A segment is the part of a row of the box between two multiples of [`partition::ALIGN`] of
//! the grid along x ([`segments`]), where a cut of a partition may fall: a card holding part of
//! a ball sums whole segments, and the rows and the tree are combined from every card's segment
//! sums. A segment without terms, a row without segments, adds nothing (`-0.0`, the identity of
//! the addition).

use std::collections::HashMap;
use std::ops::Range;

use rayon::prelude::*;
use vessels::{Capsule, TreeId};

use crate::fractions::{SAMPLES, samples_inside, voxel_ranges};
use crate::partition;
use crate::problem::well_conductance;
use crate::reduce::{Plain, tree_combine};
use crate::{Fractions, GraphTerminal, Grid, VesselGraph, VoxelError};

/// The coupling of one terminal node of a tree to the tissue voxels of the ball around its
/// terminal point (trees mode).
///
/// The node exchanges with each voxel `n` of the ball through the conductance `g_n = G w_n`, for
/// the conductance `G` of the terminal and the voxel's weight `w_n`. `G` is the well conductance
/// ([`well_conductance`]), or, where the study gives the tree a total terminal conductance, with
/// the terminal's share `G_t` of it (`perfusion.terminal_conductance_total_um3_per_s_pa` over the
/// tree's terminals, the vessels below the terminal the tree does not resolve), the two in
/// series, `1 / (1 / G_well + 1 / G_t)`. The weight `w_n` is the
/// voxel's overlap with the ball, the share of its [`crate::fractions::SAMPLES_PER_AXIS`] cubed
/// samples within the ball's radius of the terminal point (as [`crate::Fractions`] samples the
/// lumen), times its tissue fraction, normalised to sum 1 over the ball. Voxels of weight 0,
/// outside the ball or wholly lumen, are left out, and the part of a ball beyond the box faces
/// holds no voxel, so the weights of a ball the box or the lumen cut are renormalised over its
/// tissue voxels and the `g_n` always sum to `G`. Balls of terminals close to each other overlap:
/// a voxel they share is linked to each, and their exchanges add.
///
/// The links are no list: [`Wells::for_each_link`] and [`Wells::for_each_covering`] find them
/// from the ball's box ([`Well::origin`], [`Well::size`]) and the voxels' tissue fractions, and
/// a link's conductance is `(G w_n) / W` with `W` the sum of the unnormalised weights
/// ([`Well::weight`]), each computed in double in this order.
#[derive(Debug, Clone, PartialEq)]
pub struct Well {
    /// The terminal, by its index in [`VesselGraph::terminals`].
    pub terminal: u32,
    /// The terminal's node, by its index in [`VesselGraph::nodes`].
    pub node: u32,
    /// The conductance `G` of the terminal in um^3/(s Pa), the well's in series with the tree's
    /// terminal conductance where the study gives one.
    pub conductance: f64,
    /// The sum `W` of the weights of the ball's voxels before their normalisation, the share of
    /// each voxel's samples inside the ball times its tissue fraction, in the order of the
    /// voxels.
    pub weight: f64,
    /// The sum of the conductances of the well's links in the order of its voxels: `G` to its
    /// rounding, the coupling of the node to the tissue.
    pub total: f64,
    /// The first voxel of the ball's box along x, y and z: the box of the voxels the ball's
    /// bounding box meets.
    pub origin: [u32; 3],
    /// The voxels of the box along x, y and z.
    pub size: [u32; 3],
    /// The first row of the box in [`Wells`]' rows, its rows along x ordered by y, then z.
    pub(crate) rows: u64,
    /// The first segment of the box among the segments of the boxes' rows ([`segments`]), its
    /// rows' segments row after row, each row's left to right.
    pub(crate) segments: u64,
    /// The first sample count of the box in [`Wells`]' sample counts.
    pub(crate) samples: u64,
}

impl Well {
    /// The segments of its box's rows ([`segments`]): as many in each row.
    pub(crate) fn box_segments(&self) -> u64 {
        let [sx, sy, sz] = self.size.map(u64::from);
        segment_count(self.origin[0] as usize, sx as usize) as u64 * sy * sz
    }
}

/// A row of a ball's box along x: of its voxels (counted from the box's first), those from
/// `first` to `end` (exclusive) have a sample inside the ball, and of those, the voxels from
/// `inner` to `outer` have every sample inside; the sample counts of the others in the row, from
/// `first` to `inner` and then from `outer` to `end`, are at `samples` from the ball's first.
/// The layout of `kernels/wells.cu`'s `BallRow`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct BallRow {
    /// The first voxel with a sample inside.
    pub(crate) first: u16,
    /// The first voxel with every sample inside.
    pub(crate) inner: u16,
    /// The voxel after the last with every sample inside.
    pub(crate) outer: u16,
    /// The voxel after the last with a sample inside.
    pub(crate) end: u16,
    /// Where the row's sample counts start among the ball's.
    pub(crate) samples: u32,
}

impl BallRow {
    /// The samples inside the ball of the voxel `x` of the row (counted from the box's first),
    /// with `samples` the ball's sample counts from the row's.
    fn inside(&self, x: usize, samples: &[u8]) -> u32 {
        let (first, inner, outer, end) = (
            usize::from(self.first),
            usize::from(self.inner),
            usize::from(self.outer),
            usize::from(self.end),
        );
        if x < first || x >= end {
            0
        } else if x >= inner && x < outer {
            SAMPLES as u32
        } else if x < inner {
            u32::from(samples[x - first])
        } else {
            u32::from(samples[inner - first + x - outer])
        }
    }
}

/// The voxels of a row of `len` voxels along x whose first voxel is the grid's `origin_x`, split
/// at the grid's multiples of [`partition::ALIGN`]: the segments of the row, as ranges of its
/// voxels counted from its first, left to right (none for no voxel).
pub fn segments(origin_x: usize, len: usize) -> impl Iterator<Item = Range<usize>> {
    let end = origin_x + len;
    let mut at = origin_x;
    std::iter::from_fn(move || {
        if at >= end {
            return None;
        }
        let next = ((at / partition::ALIGN + 1) * partition::ALIGN).min(end);
        let segment = at - origin_x..next - origin_x;
        at = next;
        Some(segment)
    })
}

/// The number of [`segments`] of a row of `len` voxels from the grid's `origin_x` along x.
pub(crate) fn segment_count(origin_x: usize, len: usize) -> usize {
    if len == 0 {
        0
    } else {
        (origin_x + len - 1) / partition::ALIGN - origin_x / partition::ALIGN + 1
    }
}

/// The sum of a ball in the shape of every ball sum (the module's): `rows[r]` the sums of the
/// segments of the box's row `r` left to right (each its terms left to right from `-0.0`), the
/// rows in their order (along x, by y then z). Each row's segments' sums are added left to right
/// from `-0.0` and the rows' sums combined by [`tree_combine`].
pub fn ball_sum(rows: &[Vec<f64>]) -> f64 {
    let rows: Vec<Plain> = (rows.iter())
        .map(|segments| Plain(segments.iter().fold(-0.0, |row, s| row + s)))
        .collect();
    tree_combine(&rows).0
}

/// A ball sum ([`ball_sum`]) taken term by term in the order of the box's voxels, each term with
/// its row and its segment: the scratch of the sums over a ball's links, reused from ball to
/// ball.
#[derive(Debug, Clone, Default)]
pub(crate) struct BallSum {
    /// The sum of each row of the box's segments closed so far.
    rows: Vec<Plain>,
    /// The row and the segment (the grid's x over [`partition::ALIGN`]) of the open segment.
    at: (usize, usize),
    /// The sum of the open segment's terms.
    open: f64,
}

impl BallSum {
    /// Starts the sum of a ball whose box has `rows` rows.
    pub(crate) fn start(&mut self, rows: usize) {
        self.rows.clear();
        self.rows.resize(rows, Plain(-0.0));
        self.at = (0, 0);
        self.open = -0.0;
    }

    /// Adds the term `x` of a voxel of the box's row `row` in the segment `segment` (the grid's x
    /// over [`partition::ALIGN`]); the terms come in the order of the box's voxels.
    pub(crate) fn add(&mut self, row: usize, segment: usize, x: f64) {
        if (row, segment) != self.at {
            self.close();
            self.at = (row, segment);
        }
        self.open += x;
    }

    /// Adds the open segment's sum to its row's.
    fn close(&mut self) {
        let (row, _) = self.at;
        self.rows[row].0 += self.open;
        self.open = -0.0;
    }

    /// The ball's sum: the rows' sums combined by [`tree_combine`] (0 for a box of no rows).
    pub(crate) fn finish(&mut self) -> f64 {
        if !self.rows.is_empty() {
            self.close();
        }
        tree_combine(&self.rows).0
    }
}

/// The bins of the wells: a coarse grid of cubes of `edge` voxels over the box, each listing the
/// wells whose balls reach it, in their order ([`bins`]).
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Bins {
    /// The voxels along an edge of a bin.
    pub(crate) edge: u32,
    /// The bins along x, y and z.
    pub(crate) dims: [u32; 3],
    /// Where each bin's wells start in `wells`, and their end.
    pub(crate) offsets: Vec<u32>,
    /// The wells of each bin, ascending.
    pub(crate) wells: Vec<u32>,
}

/// The counts the wells' arrays have, for the device memory of a solve ([`crate::cuda::memory`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WellSizes {
    /// The wells.
    pub wells: u64,
    /// The rows of their boxes.
    pub rows: u64,
    /// The segments of their boxes' rows ([`segments`]).
    pub segments: u64,
    /// The sample counts of the voxels on the balls' surfaces.
    pub samples: u64,
    /// The bins.
    pub bins: u64,
    /// The wells listed in the bins.
    pub binned: u64,
    /// The wells' links: the voxels of their balls of a weight above 0, a ball's each.
    pub links: u64,
}

/// The wells of a problem's terminals ([`Well`]), their balls' rows and the bins that find the
/// balls reaching a voxel: none in the beads mode.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Wells {
    /// The radius of the balls in um.
    ball_um: f64,
    /// The voxels of the grid along x, y and z.
    dims: [usize; 3],
    /// The well of each terminal, in the order of [`VesselGraph::terminals`].
    wells: Vec<Well>,
    /// The rows of the balls' boxes, ball after ball.
    pub(crate) rows: Vec<BallRow>,
    /// The sample counts of the voxels on the balls' surfaces, ball after ball.
    pub(crate) samples: Vec<u8>,
    /// The bins of the wells.
    pub(crate) bins: Bins,
    /// The wells' links ([`WellSizes::links`]).
    links: u64,
}

/// The weight of a voxel with `inside` samples inside a ball and the tissue fraction `tissue`,
/// before the normalisation: `inside / SAMPLES * tissue`, in double in this order.
pub(crate) fn weight(inside: u32, tissue: f32) -> f64 {
    f64::from(inside) / SAMPLES as f64 * f64::from(tissue)
}

/// A pressure in single precision as a pair of floats `(hi, lo)`: `hi` the pressure `p` rounded
/// to float, `lo` the rest `p - hi` (exact in double) rounded to float (`wells.cuh`'s
/// `split_pressure`).
pub(crate) fn split_pressure(p: f64) -> (f32, f32) {
    let hi = p as f32;
    (hi, (p - f64::from(hi)) as f32)
}

/// The flow from its node into its voxel of a well's link in single precision, `g (p_n - p_v)` in
/// float from the ball's `G / W` rounded to float once (`gw`), the voxel's weight `inside /
/// SAMPLES * t` and the pressures' difference from their pairs ([`split_pressure`]), each in this
/// order: what the single precision sweep walks and stores (`wells.cuh`'s `link_flow_single`, the
/// same bits). Positive into the voxel, negative into the node, 0 for none.
pub(crate) fn link_flow_single(
    gw: f32,
    inside: u32,
    t: f32,
    pn: (f32, f32),
    pv: (f32, f32),
) -> f32 {
    let weight = inside as f32 * (1.0 / SAMPLES as f32) * t;
    let g = gw * weight;
    let dp = (pn.0 - pv.0) + (pn.1 - pv.1);
    g * dp
}

impl Wells {
    /// The wells of the terminals of `graph` on `grid` with the tissue fractions of `fractions`,
    /// the tissue's conductivity `sigma` in um^2/(s Pa), the balls' radius `ball_um` and the
    /// conductance of each terminal `terminal_g` of the trees that have one, by tree
    /// ([`crate::problem::terminal_share`]), a terminal per task on the
    /// threads of the rayon pool: the same bit for bit on any number of them.
    ///
    /// Errors: the error of the first terminal in their order that has one,
    /// [`VoxelError::Terminal`] naming it for a ball below twice its vessel radius
    /// ([`well_conductance`]), a ball that holds no sample point of the voxels and a ball that
    /// reaches no tissue (every voxel in it wholly lumen); [`VoxelError::Capacity`] for a ball
    /// wider than 65535 voxels and for bins that list more than `u32::MAX` wells in all.
    pub(crate) fn new(
        grid: &Grid,
        graph: &VesselGraph,
        fractions: &Fractions,
        sigma: f64,
        ball_um: f64,
        terminal_g: &HashMap<TreeId, f64>,
    ) -> Result<Wells, VoxelError> {
        let balls: Vec<Result<Ball, VoxelError>> = (graph.terminals.par_iter().enumerate())
            .map(|(t, terminal)| {
                let series = terminal_g.get(&terminal.tree);
                ball(
                    grid,
                    t as u32,
                    terminal,
                    fractions,
                    sigma,
                    ball_um,
                    series.copied(),
                )
            })
            .collect();
        let mut wells = Vec::with_capacity(balls.len());
        let (mut rows, mut samples, mut links) = (Vec::new(), Vec::new(), 0);
        let mut segment_count = 0;
        for ball in balls {
            let mut ball = ball?;
            ball.well.rows = rows.len() as u64;
            ball.well.segments = segment_count;
            segment_count += ball.well.box_segments();
            ball.well.samples = samples.len() as u64;
            rows.extend(ball.rows);
            samples.extend(ball.samples);
            links += ball.links;
            wells.push(ball.well);
        }
        let bins = bins(grid.dims, &wells, &rows)?;
        Ok(Wells {
            ball_um,
            dims: grid.dims,
            wells,
            rows,
            samples,
            bins,
            links,
        })
    }

    /// The voxels of the grid along x, y and z.
    pub(crate) fn dims(&self) -> [usize; 3] {
        self.dims
    }

    /// The radius of the balls in um (0 without wells).
    pub fn ball_um(&self) -> f64 {
        self.ball_um
    }

    /// The wells, in the order of the terminals.
    pub fn wells(&self) -> &[Well] {
        &self.wells
    }

    /// The number of wells.
    pub fn len(&self) -> usize {
        self.wells.len()
    }

    /// Whether there is no well (the beads mode).
    pub fn is_empty(&self) -> bool {
        self.wells.is_empty()
    }

    /// The counts of the wells' arrays.
    pub fn sizes(&self) -> WellSizes {
        let count = |n: usize| n as u64;
        WellSizes {
            wells: count(self.wells.len()),
            rows: count(self.rows.len()),
            segments: self
                .wells
                .last()
                .map_or(0, |w| w.segments + w.box_segments()),
            samples: count(self.samples.len()),
            bins: count(self.bins.offsets.len().saturating_sub(1)),
            binned: count(self.bins.wells.len()),
            links: self.links,
        }
    }

    /// The samples of the voxel `ijk` inside the ball of well `w`: 0 outside its box.
    pub(crate) fn inside(&self, w: usize, ijk: [usize; 3]) -> u32 {
        let well = &self.wells[w];
        let mut at = [0usize; 3];
        for a in 0..3 {
            let o = well.origin[a] as usize;
            if ijk[a] < o || ijk[a] - o >= well.size[a] as usize {
                return 0;
            }
            at[a] = ijk[a] - o;
        }
        let row = &self.rows[well.rows as usize + at[1] + well.size[1] as usize * at[2]];
        let from = well.samples as usize + row.samples as usize;
        row.inside(at[0], &self.samples[from..])
    }

    /// The conductance of the link of well `w` to a voxel of the weight `weight` (above 0):
    /// `(G weight) / W` ([`Well`]).
    pub(crate) fn conductance(&self, w: usize, weight: f64) -> f64 {
        let well = &self.wells[w];
        well.conductance * weight / well.weight
    }

    /// Calls `f` with the voxel (its linear index, [`Grid::index`]) and the conductance of each
    /// link of the well `w` with the voxels' tissue fractions of `fractions`, in the order of the
    /// voxels: those of its ball of a weight above 0.
    pub fn for_each_link(&self, w: usize, fractions: &Fractions, mut f: impl FnMut(usize, f64)) {
        self.for_each_link_in_segments(w, fractions, |_, _, v, g| f(v, g));
    }

    /// The number of rows along x of the box of the well `w`'s ball, `size[1] * size[2]`.
    pub(crate) fn box_rows(&self, w: usize) -> usize {
        let [_, sy, sz] = self.wells[w].size;
        sy as usize * sz as usize
    }

    /// The sum over the links of the well `w` with the voxels' tissue fractions of `fractions` of
    /// the term `term(v, g)` of each link's voxel `v` and conductance `g`, in the shape of every
    /// ball sum ([`ball_sum`]), `sum` its scratch.
    pub(crate) fn sum_links(
        &self,
        w: usize,
        fractions: &Fractions,
        sum: &mut BallSum,
        mut term: impl FnMut(usize, f64) -> f64,
    ) -> f64 {
        sum.start(self.box_rows(w));
        self.for_each_link_in_segments(w, fractions, |row, segment, v, g| {
            sum.add(row, segment, term(v, g));
        });
        sum.finish()
    }

    /// [`Wells::for_each_link`], calling `f` with the row of each link's voxel in the box of the
    /// ball (`y + size[1] z` of its place in the box, below [`Wells::box_rows`]) and its segment
    /// (the grid's x over [`partition::ALIGN`], [`segments`]) besides.
    pub(crate) fn for_each_link_in_segments(
        &self,
        w: usize,
        fractions: &Fractions,
        mut f: impl FnMut(usize, usize, usize, f64),
    ) {
        let well = &self.wells[w];
        self.for_each_inside_in_segments(w, fractions, |at, segment, v, inside, t| {
            let w_v = weight(inside, t);
            if w_v > 0.0 {
                f(at, segment, v, well.conductance * w_v / well.weight);
            }
        });
    }

    /// Calls `f` with the row, the segment, the voxel, its samples inside the ball and its tissue
    /// fraction of each voxel of the box of the well `w` with a sample inside its ball, in the
    /// order of the voxels ([`Wells::for_each_link_in_segments`], which takes those of a weight
    /// above 0 of them).
    pub(crate) fn for_each_inside_in_segments(
        &self,
        w: usize,
        fractions: &Fractions,
        mut f: impl FnMut(usize, usize, usize, u32, f32),
    ) {
        let well = &self.wells[w];
        let [_, sy, sz] = well.size.map(|n| n as usize);
        let [ox, oy, oz] = well.origin.map(|n| n as usize);
        let [nx, ny, _] = self.dims;
        for z in 0..sz {
            for y in 0..sy {
                let at = y + sy * z;
                let row = &self.rows[well.rows as usize + at];
                let samples = &self.samples[well.samples as usize + row.samples as usize..];
                let base = ox + nx * (oy + y + ny * (oz + z));
                for x in usize::from(row.first)..usize::from(row.end) {
                    let v = base + x;
                    let segment = (ox + x) / partition::ALIGN;
                    f(at, segment, v, row.inside(x, samples), fractions.tissue(v));
                }
            }
        }
    }

    /// The links of the well `w` with the voxels' tissue fractions of `fractions`
    /// ([`Wells::for_each_link`]): its voxels (their positions in the whole grid) and their
    /// conductances, in the order of the voxels.
    pub fn links(&self, w: usize, fractions: &Fractions) -> (Vec<u64>, Vec<f64>) {
        let (mut voxels, mut g) = (Vec::new(), Vec::new());
        self.for_each_link(w, fractions, |v, g_v| {
            voxels.push(v as u64);
            g.push(g_v);
        });
        (voxels, g)
    }

    /// The number of links of the well `w` with the voxels' tissue fractions of `fractions`.
    pub fn link_count(&self, w: usize, fractions: &Fractions) -> u64 {
        let mut n = 0;
        self.for_each_link(w, fractions, |_, _| n += 1);
        n
    }

    /// The number of links of all wells with the voxels' tissue fractions of `fractions`, the wells
    /// on the threads of the rayon pool.
    pub fn links_total(&self, fractions: &Fractions) -> u64 {
        (0..self.wells.len())
            .into_par_iter()
            .map(|w| self.link_count(w, fractions))
            .sum()
    }

    /// Calls `f` with the well and the conductance of each link of the voxel `v` (its linear
    /// index) of the tissue fraction `tissue`, in the order of the wells: those whose balls hold
    /// a sample of it, where its tissue fraction is above 0.
    pub fn for_each_covering(&self, v: usize, tissue: f32, mut f: impl FnMut(usize, f64)) {
        self.for_each_covering_inside(v, tissue, |w, inside| {
            let w_v = weight(inside, tissue);
            if w_v > 0.0 {
                f(w, self.conductance(w, w_v));
            }
        });
    }

    /// Calls `f` with the well and the voxel's samples inside its ball of each well whose ball
    /// holds a sample of the voxel `v` (its linear index), in the order of the wells, where its
    /// tissue fraction `tissue` is above 0 ([`Wells::for_each_covering`]).
    pub(crate) fn for_each_covering_inside(
        &self,
        v: usize,
        tissue: f32,
        mut f: impl FnMut(usize, u32),
    ) {
        if self.wells.is_empty() || tissue.is_nan() || tissue <= 0.0 {
            return;
        }
        let ijk = crate::grid::ijk(self.dims, v);
        let bins = &self.bins;
        let edge = bins.edge as usize;
        let [bx, by, _] = bins.dims.map(|n| n as usize);
        let bin = ijk[0] / edge + bx * (ijk[1] / edge + by * (ijk[2] / edge));
        let range = bins.offsets[bin] as usize..bins.offsets[bin + 1] as usize;
        for &w in &bins.wells[range] {
            let w = w as usize;
            let inside = self.inside(w, ijk);
            if inside != 0 {
                f(w, inside);
            }
        }
    }

    /// The ball's `G / W` of the well `w` rounded to float once, as the single precision sweep
    /// walks its links with it ([`link_flow_single`]).
    pub(crate) fn gw_single(&self, w: usize) -> f32 {
        let well = &self.wells[w];
        (well.conductance / well.weight) as f32
    }

    /// The wells of each of `nodes` nodes in compressed rows: node `n`'s are
    /// `wells[offsets[n]..offsets[n + 1]]`, in their order.
    pub(crate) fn by_node(&self, nodes: usize) -> (Vec<u32>, Vec<u32>) {
        let mut offsets = vec![0u32; nodes + 1];
        for well in &self.wells {
            offsets[well.node as usize + 1] += 1;
        }
        for n in 0..nodes {
            offsets[n + 1] += offsets[n];
        }
        let mut next = offsets.clone();
        let mut wells = vec![0u32; self.wells.len()];
        for (w, well) in self.wells.iter().enumerate() {
            let at = &mut next[well.node as usize];
            wells[*at as usize] = w as u32;
            *at += 1;
        }
        (offsets, wells)
    }
}

#[cfg(test)]
impl Wells {
    /// The wells of balls of `ball_um` on `grid` with the tissue fractions of `fractions`, each a
    /// node, its point and its conductance `G`, of the terminals 0, 1, ... in this order: wells of
    /// chosen conductances for the tests.
    pub(crate) fn of_balls(
        grid: &Grid,
        fractions: &Fractions,
        ball_um: f64,
        balls: &[(u32, [f64; 3], f64)],
    ) -> Wells {
        let error = |message: String| VoxelError::Cuda(message);
        let mut wells = Vec::new();
        let (mut rows, mut samples, mut links) = (Vec::new(), Vec::new(), 0);
        let mut segment_count = 0;
        for (t, &(node, at_um, g)) in balls.iter().enumerate() {
            let mut ball = ball_of(grid, (t as u32, node, at_um), g, fractions, ball_um, &error)
                .expect("a ball with tissue");
            ball.well.rows = rows.len() as u64;
            ball.well.segments = segment_count;
            segment_count += ball.well.box_segments();
            ball.well.samples = samples.len() as u64;
            rows.extend(ball.rows);
            samples.extend(ball.samples);
            links += ball.links;
            wells.push(ball.well);
        }
        let bins = bins(grid.dims, &wells, &rows).expect("bins of a 32-bit count");
        Wells {
            ball_um,
            dims: grid.dims,
            wells,
            rows,
            samples,
            bins,
            links,
        }
    }
}

/// A well and its box's rows and sample counts, before they join the others'.
struct Ball {
    /// The well, its rows and samples from 0.
    well: Well,
    /// The rows of its box.
    rows: Vec<BallRow>,
    /// The sample counts of its surface's voxels.
    samples: Vec<u8>,
    /// Its links: the voxels of its ball of a weight above 0.
    links: u64,
}

/// The well of `terminal`, the terminal `t` of the graph, with the terminal conductance `series`
/// in series with its well conductance where there is one: the well's conductances sum to `1 /
/// (1 / G + 1 / series)`, split over its voxels by their weights.
fn ball(
    grid: &Grid,
    t: u32,
    terminal: &GraphTerminal,
    fractions: &Fractions,
    sigma: f64,
    ball_um: f64,
    series: Option<f64>,
) -> Result<Ball, VoxelError> {
    let error = |message: String| VoxelError::Terminal {
        tree: terminal.tree,
        at_um: terminal.at_um,
        message,
    };
    let g_well =
        well_conductance(sigma, terminal.radius_um, ball_um).map_err(|e| error(e.to_string()))?;
    let conductance = match series {
        Some(g_terminal) => 1.0 / (1.0 / g_well + 1.0 / g_terminal),
        None => g_well,
    };
    let at = (t, terminal.node, terminal.at_um);
    ball_of(grid, at, conductance, fractions, ball_um, &error)
}

/// The well of the terminal `t` at the node `node` and the point `at_um` of the conductance
/// `conductance`: its ball of `ball_um` over the voxels of `grid` with the tissue fractions
/// `tissue`, `error` naming the terminal.
fn ball_of(
    grid: &Grid,
    (t, node, at_um): (u32, u32, [f64; 3]),
    conductance: f64,
    fractions: &Fractions,
    ball_um: f64,
    error: &dyn Fn(String) -> VoxelError,
) -> Result<Ball, VoxelError> {
    let sphere = Capsule {
        a: at_um,
        b: at_um,
        r: ball_um,
    };
    let no_sample = || {
        error(format!(
            "its ball of {ball_um} um holds no sample point of the {h} um voxels: make \
             terminal_ball_um at least {h} um, the voxel size",
            h = grid.voxel_um
        ))
    };
    // The terminal lies in the closed box, so its ball meets the grid.
    let Some(ranges) = voxel_ranges(grid, &sphere) else {
        return Err(no_sample());
    };
    let origin = ranges.clone().map(|r| *r.start());
    let size = ranges.map(|r| r.end() - r.start() + 1);
    if let Some(&wide) = size.iter().find(|&&n| n > usize::from(u16::MAX)) {
        return Err(VoxelError::Capacity {
            what: "voxels along an axis of a terminal's ball".into(),
            count: wide as u64,
            limit: u64::from(u16::MAX),
            within: "a row of a ball holds",
        });
    }
    let mut rows = Vec::with_capacity(size[1] * size[2]);
    let mut samples = Vec::new();
    let mut counts = vec![0u32; size[0]];
    let (mut any, mut weights) = (0u64, Vec::new());
    for z in 0..size[2] {
        for y in 0..size[1] {
            let (j, k) = (origin[1] + y, origin[2] + z);
            for (x, count) in counts.iter_mut().enumerate() {
                *count = samples_inside(grid, &sphere, [origin[0] + x, j, k]).count_ones();
            }
            let row = BallRow::of(&counts, samples.len() as u64);
            let (first, end) = (usize::from(row.first), usize::from(row.end));
            for (x, &inside) in counts.iter().enumerate().take(end).skip(first) {
                any += u64::from(inside);
                if !(x >= usize::from(row.inner) && x < usize::from(row.outer)) {
                    samples.push(inside as u8);
                }
                let w = weight(inside, fractions.tissue(grid.index([origin[0] + x, j, k])));
                if w > 0.0 {
                    weights.push(w);
                }
            }
            rows.push(row);
        }
    }
    if any == 0 {
        return Err(no_sample());
    }
    let weight: f64 = weights.iter().sum();
    if weight == 0.0 {
        return Err(error(format!(
            "its ball of {ball_um} um reaches no tissue: every voxel in it is wholly lumen"
        )));
    }
    let total = weights.iter().map(|w| conductance * w / weight).sum();
    if samples.len() as u64 > u64::from(u32::MAX) {
        return Err(VoxelError::Capacity {
            what: "sample counts of a terminal's ball".into(),
            count: samples.len() as u64,
            limit: u64::from(u32::MAX),
            within: "a 32-bit offset holds",
        });
    }
    Ok(Ball {
        well: Well {
            terminal: t,
            node,
            conductance,
            weight,
            total,
            origin: origin.map(|n| n as u32),
            size: size.map(|n| n as u32),
            rows: 0,
            segments: 0,
            samples: 0,
        },
        rows,
        samples,
        links: weights.len() as u64,
    })
}

impl BallRow {
    /// The row of the sample counts `counts` of its voxels, its counts kept from `at` among the
    /// ball's: the voxels with a sample inside from the first to the last, of them the longest
    /// run of voxels with every sample inside (the first of equals), the others' counts kept.
    fn of(counts: &[u32], at: u64) -> BallRow {
        let full = SAMPLES as u32;
        let Some(first) = counts.iter().position(|&c| c > 0) else {
            return BallRow {
                samples: at as u32,
                ..BallRow::default()
            };
        };
        let end = counts
            .iter()
            .rposition(|&c| c > 0)
            .expect("a count above 0")
            + 1;
        let (mut inner, mut outer) = (first, first);
        let mut x = first;
        while x < end {
            if counts[x] == full {
                let start = x;
                while x < end && counts[x] == full {
                    x += 1;
                }
                if x - start > outer - inner {
                    (inner, outer) = (start, x);
                }
            } else {
                x += 1;
            }
        }
        BallRow {
            first: first as u16,
            inner: inner as u16,
            outer: outer as u16,
            end: end as u16,
            samples: at as u32,
        }
    }
}

/// The fewest voxels along a bin's edge: about a bin per 8 voxels at most (more on small or odd
/// grids, whose bins at the upper faces are cut), so that the bins' offsets (4 bytes a bin) take
/// about half a byte per voxel at most however small the balls. Wider bins list more wells for a
/// voxel to pass over: at 4 voxels a step of the explicit transport of set 1000 trees at 1000 um
/// (balls 9 voxels wide, bins of 2) took 19 % longer.
pub(crate) const MIN_BIN_EDGE: usize = 2;

/// The bins of `wells`, the rows of their boxes in `rows`, over a grid of `dims` voxels: cubes of
/// an eighth of the widest box, at least [`MIN_BIN_EDGE`] voxels, each listing the wells whose
/// balls meet it (a row of the box with a voxel of a sample inside the ball in the bin),
/// ascending. A voxel's bin lists every ball that holds a sample of it, and of the others only
/// those that reach the bin: not the corners of their boxes, which the balls leave empty.
///
/// Errors: [`VoxelError::Capacity`] where the wells listed pass a 32-bit offset.
fn bins(dims: [usize; 3], wells: &[Well], rows: &[BallRow]) -> Result<Bins, VoxelError> {
    if wells.is_empty() {
        return Ok(Bins::default());
    }
    let widest = (wells.iter())
        .flat_map(|w| w.size)
        .max()
        .expect("a well")
        .max(1);
    let edge = (widest.div_ceil(8) as usize).max(MIN_BIN_EDGE);
    let nb = dims.map(|n| n.div_ceil(edge).max(1));
    let met: Vec<Vec<usize>> = (wells.par_iter())
        .map(|w| bins_of_ball(w, rows, edge, nb))
        .collect();
    ensure_binned_fits(met.iter().map(|b| b.len() as u64).sum())?;
    let mut offsets = vec![0u32; nb.iter().product::<usize>() + 1];
    for &b in met.iter().flatten() {
        offsets[b + 1] += 1;
    }
    for b in 0..offsets.len() - 1 {
        offsets[b + 1] += offsets[b];
    }
    let mut next = offsets.clone();
    let mut listed = vec![0u32; *offsets.last().expect("a bin") as usize];
    for (w, bins) in met.iter().enumerate() {
        for &b in bins {
            listed[next[b] as usize] = w as u32;
            next[b] += 1;
        }
    }
    Ok(Bins {
        edge: edge as u32,
        dims: nb.map(|n| n as u32),
        offsets,
        wells: listed,
    })
}

/// The bins of `edge` voxels, `nb` of them along x, y and z, that the ball of `well` meets (its
/// rows among `rows`): those that hold a voxel of a row of its box from the row's first voxel
/// with a sample inside the ball to its last, ascending.
fn bins_of_ball(well: &Well, rows: &[BallRow], edge: usize, nb: [usize; 3]) -> Vec<usize> {
    let origin = well.origin.map(|n| n as usize);
    let size = well.size.map(|n| n as usize);
    let first = origin.map(|o| o / edge);
    let span: [usize; 3] = std::array::from_fn(|a| (origin[a] + size[a] - 1) / edge - first[a] + 1);
    let mut met = vec![false; span.iter().product()];
    let box_rows = &rows[well.rows as usize..][..size[1] * size[2]];
    for (at, row) in box_rows.iter().enumerate() {
        if row.first >= row.end {
            continue;
        }
        let (y, z) = (at % size[1], at / size[1]);
        let j = (origin[1] + y) / edge - first[1];
        let k = (origin[2] + z) / edge - first[2];
        let from = (origin[0] + usize::from(row.first)) / edge - first[0];
        let to = (origin[0] + usize::from(row.end) - 1) / edge - first[0];
        for i in from..=to {
            met[i + span[0] * (j + span[1] * k)] = true;
        }
    }
    let mut bins = Vec::new();
    for k in 0..span[2] {
        for j in 0..span[1] {
            for i in 0..span[0] {
                if met[i + span[0] * (j + span[1] * k)] {
                    bins.push(first[0] + i + nb[0] * (first[1] + j + nb[1] * (first[2] + k)));
                }
            }
        }
    }
    bins
}

/// Refuses bins listing `entries` wells in all, which their 32-bit offsets do not hold.
///
/// Errors: [`VoxelError::Capacity`] past `u32::MAX`.
fn ensure_binned_fits(entries: u64) -> Result<(), VoxelError> {
    if entries > u64::from(u32::MAX) {
        return Err(VoxelError::Capacity {
            what: "wells listed in the bins of the balls".into(),
            count: entries,
            limit: u64::from(u32::MAX),
            within: "a 32-bit offset holds",
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use vessels::TreeId;

    use super::*;

    /// The sign of `x`: -1, 0 or 1.
    fn sign(x: f64) -> i32 {
        if x > 0.0 {
            1
        } else if x < 0.0 {
            -1
        } else {
            0
        }
    }

    #[test]
    fn a_single_precision_link_never_flows_against_the_pressures() {
        // The flow of a link in single precision from the pressures split into pairs of floats
        // has the sign of the difference of the double pressures or is 0, never the other sign:
        // at adjacent doubles, adjacent floats and the doubles around them, across a binade's
        // boundary, with equal high parts, at negative pressures and about 0.
        let flows = |pn: f64, pv: f64| {
            let q = link_flow_single(
                1.0,
                SAMPLES as u32,
                1.0,
                split_pressure(pn),
                split_pressure(pv),
            );
            (sign(f64::from(q)), sign(pn - pv))
        };
        let mut pressures = Vec::new();
        for base in [540.4f64, 1024.0, 1000.0, 1e-3, 0.0, -540.4, -1024.0, 3.0e5] {
            let float = base as f32;
            for f in [float, float.next_up(), float.next_down()] {
                let f = f64::from(f);
                pressures.extend([f, f.next_up(), f.next_down(), f + f * 2f64.powi(-25)]);
                pressures.extend([f - f * 2f64.powi(-25), f + f * 2f64.powi(-24)]);
            }
        }
        let (mut zeros, mut pairs) = (0, 0);
        for &pn in &pressures {
            for &pv in &pressures {
                let (single, double) = flows(pn, pv);
                assert!(
                    single == double || single == 0,
                    "the pressures {pn:e} and {pv:e}: the double's sign {double}, single's {single}"
                );
                zeros += usize::from(single == 0 && double != 0);
                pairs += 1;
            }
        }
        eprintln!("{pairs} pairs of pressures, {zeros} links of single precision 0 against double");
    }

    #[test]
    fn bins_refuse_more_wells_listed_than_a_32_bit_offset_holds() {
        assert!(ensure_binned_fits(u64::from(u32::MAX)).is_ok());
        match ensure_binned_fits(u64::from(u32::MAX) + 1) {
            Err(VoxelError::Capacity { count, limit, .. }) => {
                assert_eq!(
                    (count, limit),
                    (u64::from(u32::MAX) + 1, u64::from(u32::MAX))
                );
            }
            other => panic!("{other:?}"),
        }
    }

    /// A well of a box at `origin` of `size` voxels whose rows start at `rows` among the rows.
    fn boxed(terminal: usize, origin: [u32; 3], size: [u32; 3], rows: usize) -> Well {
        Well {
            terminal: terminal as u32,
            node: 0,
            conductance: 1.0,
            weight: 1.0,
            total: 1.0,
            origin,
            size,
            rows: rows as u64,
            segments: 0,
            samples: 0,
        }
    }

    /// A row of `n` voxels with every sample inside from `first` to `end`.
    fn full_row(first: u16, end: u16) -> BallRow {
        BallRow {
            first,
            inner: first,
            outer: end,
            end,
            samples: 0,
        }
    }

    #[test]
    fn bins_of_balls_of_a_voxel_take_at_most_one_bin_per_8_voxels() {
        // Boxes of 1 to 3 voxels, every voxel inside, one at every fifth voxel of a grid of 40^3
        // voxels: the bins stay at least 2 voxels wide, and each lists the wells whose balls
        // meet it.
        let dims = [40usize; 3];
        let (mut wells, mut rows) = (Vec::new(), Vec::new());
        for k in (0..40).step_by(5) {
            for j in (0..40).step_by(5) {
                for i in (0..40).step_by(5) {
                    let size = [1 + i % 3, 1 + j % 3, 1];
                    wells.push(boxed(wells.len(), [i, j, k], size, rows.len()));
                    rows.extend((0..size[1] * size[2]).map(|_| full_row(0, size[0] as u16)));
                }
            }
        }
        let bins = bins(dims, &wells, &rows).unwrap();
        assert_eq!(bins.edge as usize, MIN_BIN_EDGE);
        let voxels: usize = dims.iter().product();
        let count = bins.offsets.len() - 1;
        assert_eq!(count, 8000);
        assert!(count * 8 <= voxels, "{count} bins for {voxels} voxels");
        for (w, well) in wells.iter().enumerate() {
            for k in 0..well.size[2] {
                for j in 0..well.size[1] {
                    for i in 0..well.size[0] {
                        let at = [0, 1, 2]
                            .map(|a| (well.origin[a] + [i, j, k][a]) as usize / MIN_BIN_EDGE);
                        let b = at[0] + 20 * (at[1] + 20 * at[2]);
                        let (from, to) = (bins.offsets[b], bins.offsets[b + 1]);
                        let listed = &bins.wells[from as usize..to as usize];
                        assert!(listed.contains(&(w as u32)), "well {w} not in bin {b}");
                        assert!(listed.is_sorted(), "bin {b}");
                    }
                }
            }
        }
    }

    #[test]
    fn bins_list_a_ball_where_it_meets_them_not_its_boxs_empty_corners() {
        // A box of 16^3 voxels at (2, 2, 2) on a grid of 24^3 voxels (bins of 2), whose rows hold
        // samples only within 5 voxels of its centre along y and z and from x 4 to 12 (a rough
        // ball), and a box of 2^3 voxels in its corner bin, full: each bin lists the first where
        // one of its voxels is in a row's run from its first voxel to its end, and the second in
        // the corner bin alone.
        let dims = [24usize; 3];
        let (n, edge) = (16usize, 2usize);
        let near = |c: usize| c.abs_diff(n / 2) <= 5;
        let rows: Vec<BallRow> = (0..n * n)
            .map(|at| match near(at % n) && near(at / n) {
                true => full_row(4, 12),
                false => BallRow::default(),
            })
            .chain((0..4).map(|_| full_row(0, 2)))
            .collect();
        let wells = [
            boxed(0, [2; 3], [n as u32; 3], 0),
            boxed(1, [2; 3], [2; 3], n * n),
        ];
        let bins = bins(dims, &wells, &rows).unwrap();
        assert_eq!(bins.edge as usize, edge);
        let nb = dims[0] / edge;
        for b in 0..bins.offsets.len() - 1 {
            let [i, j, k] = [b % nb, b / nb % nb, b / (nb * nb)];
            let voxels = |c: usize| c * edge..(c + 1) * edge;
            let meets = (voxels(j).any(|y| y >= 2 && y < 2 + n && near(y - 2)))
                && (voxels(k).any(|z| z >= 2 && z < 2 + n && near(z - 2)))
                && voxels(i).any(|x| (2 + 4..2 + 12).contains(&x));
            let mut want = Vec::new();
            if meets {
                want.push(0);
            }
            if [i, j, k] == [1, 1, 1] {
                want.push(1);
            }
            let listed = &bins.wells[bins.offsets[b] as usize..bins.offsets[b + 1] as usize];
            assert_eq!(listed, want, "bin {b} ({i}, {j}, {k})");
        }
        assert!(
            bins.wells.len() < 8 * 8 * 8 + 1,
            "the corners of the box left out"
        );
    }

    #[test]
    fn the_sum_over_a_balls_links_is_the_ball_sum_of_its_rows_segments() {
        // A ball of 130 um on voxels of 10 um, its box from x 2 to 28 of the grid: its rows run
        // across the grid's x 16, so its links' sum taken link by link (`sum_links`) is the
        // ball sum of each row's two segments, and neither the ball sum of its rows each summed
        // whole nor the serial sum of its terms (terms of one magnitude, whose sums in another
        // order round otherwise).
        let grid = Grid::new([[0.0; 3], [400.0, 300.0, 300.0]], 10.0).unwrap();
        // Tissue fractions 0.25 + (v % 7) / 8: `1 - m/64` of m 48 down to 0 in steps of 8.
        let lumen: Vec<u8> = (0..grid.len()).map(|v| 48 - 8 * (v % 7) as u8).collect();
        let tissue = Fractions::from_lumen_samples(lumen).unwrap();
        let wells = Wells::of_balls(&grid, &tissue, 130.0, &[(0, [155.0, 150.0, 150.0], 3.0)]);
        let well = &wells.wells()[0];
        let [ox, sx] = [well.origin[0] as usize, well.size[0] as usize];
        assert!(ox < 16 && ox + sx > 16, "the box from x {ox}, {sx} voxels");
        let term = |v: usize, g: f64| {
            // A hash of the voxel: a sign, a mantissa and a binary exponent from -20 to 19.
            let h = (v as u64 ^ 0x9e37_79b9).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let unit = (h >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
            g * unit * 2f64.powi((h % 40) as i32 - 20)
        };
        let got = wells.sum_links(0, &tissue, &mut BallSum::default(), term);

        let mut rows = vec![Vec::new(); wells.box_rows(0)];
        let mut terms = Vec::new();
        wells.for_each_link_in_segments(0, &tissue, |row, segment, v, g| {
            let x = grid.ijk(v)[0];
            assert_eq!(segment, x / partition::ALIGN, "voxel {v}");
            let at = (segments(ox, sx).position(|r| r.contains(&(x - ox)))).unwrap();
            let sums: &mut Vec<f64> = &mut rows[row];
            sums.resize(sums.len().max(at + 1), -0.0);
            sums[at] += term(v, g);
            terms.push(term(v, g));
        });
        assert!(
            rows.iter().any(|row| row.len() == 2),
            "no row of two segments"
        );
        assert_eq!(got.to_bits(), ball_sum(&rows).to_bits());
        let mut empty = BallSum::default();
        empty.start(0);
        assert_eq!(
            empty.finish().to_bits(),
            ball_sum(&[]).to_bits(),
            "a box of no rows"
        );
        // Terms of -0.0 sum to -0.0: the rows and the segments start at -0.0, the identity.
        let negative_zero = wells.sum_links(0, &tissue, &mut BallSum::default(), |_, _| -0.0);
        assert_eq!(
            negative_zero.to_bits(),
            (-0.0f64).to_bits(),
            "terms of -0.0"
        );
        assert_eq!(
            ball_sum(&[vec![-0.0, -0.0], vec![], vec![-0.0]]).to_bits(),
            (-0.0f64).to_bits(),
            "rows of -0.0"
        );
        let serial = terms.iter().fold(-0.0, |sum, t| sum + t);
        assert_ne!(
            got.to_bits(),
            serial.to_bits(),
            "the terms do not tell the shapes apart"
        );
        let mut whole = vec![Vec::new(); rows.len()];
        wells.for_each_link_in_segments(0, &tissue, |row, _, v, g| {
            let sums: &mut Vec<f64> = &mut whole[row];
            sums.resize(1, -0.0);
            sums[0] += term(v, g);
        });
        assert_ne!(
            got.to_bits(),
            ball_sum(&whole).to_bits(),
            "the terms do not tell a row's segments from the row"
        );
        assert_eq!(
            wells.sizes().segments,
            well.box_segments(),
            "the segments counted"
        );
        assert_eq!(well.box_segments(), 2 * wells.box_rows(0) as u64);
    }

    #[test]
    fn a_ball_holding_no_sample_is_an_error_naming_the_terminal() {
        // A ball of 10 um at a corner of voxels of 100 um, whose nearest samples lie 12.5 um
        // away along each axis: `assemble` refuses a ball below the voxel size before, so the
        // well is asked for directly.
        let grid = Grid::new([[0.0; 3], [400.0; 3]], 100.0).unwrap();
        let terminal = GraphTerminal {
            tree: TreeId::P,
            row: 0,
            node: 0,
            at_um: [200.0; 3],
            radius_um: 4.0,
            pressure_pa: None,
            flow_um3_per_s: None,
        };
        let tissue = Fractions::new(&grid, &[], &[], false);
        let Err(error) = ball(&grid, 0, &terminal, &tissue, 1.0, 10.0, None) else {
            panic!("a ball without a sample");
        };
        let VoxelError::Terminal { tree, at_um, .. } = &error else {
            panic!("{error}");
        };
        assert_eq!((*tree, *at_um), (TreeId::P, [200.0; 3]));
        let message = error.to_string();
        assert!(message.contains("no sample"), "{message}");
        assert!(
            message.contains("10 um") && message.contains("100 um"),
            "{message}"
        );
    }

    #[test]
    fn a_row_keeps_the_counts_beside_its_longest_full_run_and_finds_every_count() {
        let full = SAMPLES as u32;
        let counts = [0, 3, full, 7, full, full, full, 9, 0, 0];
        let row = BallRow::of(&counts, 5);
        assert_eq!((row.first, row.inner, row.outer, row.end), (1, 4, 7, 8));
        let kept: Vec<u8> = (1..4).chain(7..8).map(|x| counts[x] as u8).collect();
        let mut samples = vec![0u8; 5];
        samples.extend(&kept);
        for (x, &c) in counts.iter().enumerate() {
            assert_eq!(row.inside(x, &samples[5..]), c, "voxel {x}");
        }
        assert_eq!(row.inside(12, &samples[5..]), 0);
        let empty = BallRow::of(&[0, 0], 9);
        assert_eq!((empty.first, empty.end, empty.samples), (0, 0, 9));
        assert_eq!(empty.inside(0, &[]), 0);
    }
}
