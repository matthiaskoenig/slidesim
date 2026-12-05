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
//! balls whose boxes meet it in their order. So a well's links run over its ball in the order of
//! the voxels, and a voxel's over its balls in the order of the terminals: the orders the
//! explicit links had, whose sums therefore keep their bits.

use std::collections::BTreeMap;

use contracts::TerminalTree;
use rayon::prelude::*;
use vessels::Capsule;

use crate::fractions::{SAMPLES, samples_inside, voxel_ranges};
use crate::problem::{terminal_tree, well_conductance};
use crate::{GraphTerminal, Grid, VesselGraph, VoxelError};

/// The coupling of one terminal node of a tree to the tissue voxels of the ball around its
/// terminal point (trees mode).
///
/// The node exchanges with each voxel `n` of the ball through the conductance `g_n = G w_n`, for
/// the conductance `G` of the terminal and the voxel's weight `w_n`. `G` is the well conductance
/// ([`well_conductance`]), or, where the study gives the terminals of the tree a conductance
/// `G_t` (`perfusion.terminal_conductance_um3_per_s_pa`, the vessels below the terminal the tree
/// does not resolve), the two in series, `1 / (1 / G_well + 1 / G_t)`. The weight `w_n` is the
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
    /// The first sample count of the box in [`Wells`]' sample counts.
    pub(crate) samples: u64,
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

/// The bins of the wells: a coarse grid of cubes of `edge` voxels over the box, each listing the
/// wells whose boxes meet it, in their order.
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
    /// The sample counts of the voxels on the balls' surfaces.
    pub samples: u64,
    /// The bins.
    pub bins: u64,
    /// The wells listed in the bins.
    pub binned: u64,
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
}

/// The weight of a voxel with `inside` samples inside a ball and the tissue fraction `tissue`,
/// before the normalisation: `inside / SAMPLES * tissue`, in double in this order.
pub(crate) fn weight(inside: u32, tissue: f32) -> f64 {
    f64::from(inside) / SAMPLES as f64 * f64::from(tissue)
}

impl Wells {
    /// The wells of the terminals of `graph` on `grid` with the tissue fractions `tissue`, the
    /// tissue's conductivity `sigma` in um^2/(s Pa), the balls' radius `ball_um` and the
    /// terminal conductances `terminal_g` of the trees that have one, a terminal per task on the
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
        tissue: &[f32],
        sigma: f64,
        ball_um: f64,
        terminal_g: &BTreeMap<TerminalTree, f64>,
    ) -> Result<Wells, VoxelError> {
        let balls: Vec<Result<Ball, VoxelError>> = (graph.terminals.par_iter().enumerate())
            .map(|(t, terminal)| {
                let series = terminal_tree(terminal.tree).and_then(|tree| terminal_g.get(&tree));
                ball(
                    grid,
                    t as u32,
                    terminal,
                    tissue,
                    sigma,
                    ball_um,
                    series.copied(),
                )
            })
            .collect();
        let mut wells = Vec::with_capacity(balls.len());
        let (mut rows, mut samples) = (Vec::new(), Vec::new());
        for ball in balls {
            let mut ball = ball?;
            ball.well.rows = rows.len() as u64;
            ball.well.samples = samples.len() as u64;
            rows.extend(ball.rows);
            samples.extend(ball.samples);
            wells.push(ball.well);
        }
        let bins = bins(grid.dims, &wells)?;
        Ok(Wells {
            ball_um,
            dims: grid.dims,
            wells,
            rows,
            samples,
            bins,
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
            samples: count(self.samples.len()),
            bins: count(self.bins.offsets.len().saturating_sub(1)),
            binned: count(self.bins.wells.len()),
        }
    }

    /// The levels of each bin's wells as a mask: bit `level(w)` of each well `w` it lists, the
    /// bins in their order (none without wells).
    pub(crate) fn bin_levels(&self, level: impl Fn(usize) -> u8) -> Vec<u32> {
        let bins = &self.bins;
        (bins.offsets.windows(2))
            .map(|o| {
                (bins.wells[o[0] as usize..o[1] as usize].iter())
                    .fold(0u32, |mask, &w| mask | 1 << level(w as usize))
            })
            .collect()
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
    /// link of the well `w` with the voxels' tissue fractions `tissue`, in the order of the
    /// voxels: those of its ball of a weight above 0.
    pub fn for_each_link(&self, w: usize, tissue: &[f32], mut f: impl FnMut(usize, f64)) {
        self.for_each_link_in_rows(w, tissue, |_, v, g| f(v, g));
    }

    /// The number of rows along x of the box of the well `w`'s ball, `size[1] * size[2]`.
    pub(crate) fn box_rows(&self, w: usize) -> usize {
        let [_, sy, sz] = self.wells[w].size;
        sy as usize * sz as usize
    }

    /// [`Wells::for_each_link`], calling `f` with the row of each link's voxel in the box of the
    /// ball besides (`y + size[1] z` of its place in the box, below [`Wells::box_rows`]).
    pub(crate) fn for_each_link_in_rows(
        &self,
        w: usize,
        tissue: &[f32],
        mut f: impl FnMut(usize, usize, f64),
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
                    let w_v = weight(row.inside(x, samples), tissue[v]);
                    if w_v > 0.0 {
                        f(at, v, well.conductance * w_v / well.weight);
                    }
                }
            }
        }
    }

    /// The links of the well `w` with the voxels' tissue fractions `tissue`
    /// ([`Wells::for_each_link`]): its voxels and their conductances, in the order of the voxels.
    pub fn links(&self, w: usize, tissue: &[f32]) -> (Vec<u32>, Vec<f64>) {
        let (mut voxels, mut g) = (Vec::new(), Vec::new());
        self.for_each_link(w, tissue, |v, g_v| {
            voxels.push(v as u32);
            g.push(g_v);
        });
        (voxels, g)
    }

    /// The number of links of the well `w` with the voxels' tissue fractions `tissue`.
    pub fn link_count(&self, w: usize, tissue: &[f32]) -> u64 {
        let mut n = 0;
        self.for_each_link(w, tissue, |_, _| n += 1);
        n
    }

    /// The number of links of all wells with the voxels' tissue fractions `tissue`, the wells on
    /// the threads of the rayon pool.
    pub fn links_total(&self, tissue: &[f32]) -> u64 {
        (0..self.wells.len())
            .into_par_iter()
            .map(|w| self.link_count(w, tissue))
            .sum()
    }

    /// Calls `f` with the well and the conductance of each link of the voxel `v` (its linear
    /// index) of the tissue fraction `tissue`, in the order of the wells: those whose balls hold
    /// a sample of it, where its tissue fraction is above 0.
    pub fn for_each_covering(&self, v: usize, tissue: f32, mut f: impl FnMut(usize, f64)) {
        if self.wells.is_empty() || tissue.is_nan() || tissue <= 0.0 {
            return;
        }
        let [nx, ny, _] = self.dims;
        let ijk = [v % nx, v / nx % ny, v / (nx * ny)];
        let bins = &self.bins;
        let edge = bins.edge as usize;
        let [bx, by, _] = bins.dims.map(|n| n as usize);
        let bin = ijk[0] / edge + bx * (ijk[1] / edge + by * (ijk[2] / edge));
        let range = bins.offsets[bin] as usize..bins.offsets[bin + 1] as usize;
        for &w in &bins.wells[range] {
            let w = w as usize;
            let inside = self.inside(w, ijk);
            if inside == 0 {
                continue;
            }
            let w_v = weight(inside, tissue);
            if w_v > 0.0 {
                f(w, self.conductance(w, w_v));
            }
        }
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
    /// The wells of balls of `ball_um` on `grid` with the tissue fractions `tissue`, each a node,
    /// its point and its conductance `G`, of the terminals 0, 1, ... in this order: wells of
    /// chosen conductances for the tests.
    pub(crate) fn of_balls(
        grid: &Grid,
        tissue: &[f32],
        ball_um: f64,
        balls: &[(u32, [f64; 3], f64)],
    ) -> Wells {
        let error = |message: String| VoxelError::Cuda(message);
        let mut wells = Vec::new();
        let (mut rows, mut samples) = (Vec::new(), Vec::new());
        for (t, &(node, at_um, g)) in balls.iter().enumerate() {
            let mut ball = ball_of(grid, (t as u32, node, at_um), g, tissue, ball_um, &error)
                .expect("a ball with tissue");
            ball.well.rows = rows.len() as u64;
            ball.well.samples = samples.len() as u64;
            rows.extend(ball.rows);
            samples.extend(ball.samples);
            wells.push(ball.well);
        }
        let bins = bins(grid.dims, &wells).expect("bins of a 32-bit count");
        Wells {
            ball_um,
            dims: grid.dims,
            wells,
            rows,
            samples,
            bins,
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
}

/// The well of `terminal`, the terminal `t` of the graph, with the terminal conductance `series`
/// in series with its well conductance where there is one: the well's conductances sum to `1 /
/// (1 / G + 1 / series)`, split over its voxels by their weights.
fn ball(
    grid: &Grid,
    t: u32,
    terminal: &GraphTerminal,
    tissue: &[f32],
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
    ball_of(grid, at, conductance, tissue, ball_um, &error)
}

/// The well of the terminal `t` at the node `node` and the point `at_um` of the conductance
/// `conductance`: its ball of `ball_um` over the voxels of `grid` with the tissue fractions
/// `tissue`, `error` naming the terminal.
fn ball_of(
    grid: &Grid,
    (t, node, at_um): (u32, u32, [f64; 3]),
    conductance: f64,
    tissue: &[f32],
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
            what: "voxels along an axis of a terminal's ball",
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
            for x in usize::from(row.first)..usize::from(row.end) {
                let inside = counts[x];
                any += u64::from(inside);
                if !(x >= usize::from(row.inner) && x < usize::from(row.outer)) {
                    samples.push(inside as u8);
                }
                let w = weight(inside, tissue[grid.index([origin[0] + x, j, k])]);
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
            what: "sample counts of a terminal's ball",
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
            samples: 0,
        },
        rows,
        samples,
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
/// grids, whose bins at the upper faces are cut), so that the bins' offsets and level masks (4
/// bytes each a bin) take about a byte per voxel at most however small the balls.
/// Wider bins list more wells for a voxel to pass over: at 4 voxels a base step of set 1000 trees
/// at 1000 um (balls 9 voxels wide, bins of 2) took 19 % longer.
pub(crate) const MIN_BIN_EDGE: usize = 2;

/// The bins of `wells` over a grid of `dims` voxels: cubes of an eighth of the widest box, at
/// least [`MIN_BIN_EDGE`] voxels, each listing the wells whose boxes meet it, ascending.
///
/// Errors: [`VoxelError::Capacity`] where the wells listed pass a 32-bit offset.
fn bins(dims: [usize; 3], wells: &[Well]) -> Result<Bins, VoxelError> {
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
    let span = |w: &Well, a: usize| {
        let o = w.origin[a] as usize;
        o / edge..=(o + w.size[a] as usize - 1) / edge
    };
    let index = |[i, j, k]: [usize; 3]| i + nb[0] * (j + nb[1] * k);
    let mut offsets = vec![0u32; nb.iter().product::<usize>() + 1];
    let visit = |w: &Well, f: &mut dyn FnMut(usize)| {
        for k in span(w, 2) {
            for j in span(w, 1) {
                for i in span(w, 0) {
                    f(index([i, j, k]));
                }
            }
        }
    };
    let entries: u64 = (wells.iter())
        .map(|w| (0..3).map(|a| span(w, a).count() as u64).product::<u64>())
        .sum();
    ensure_binned_fits(entries)?;
    for well in wells {
        visit(well, &mut |b| offsets[b + 1] += 1);
    }
    for b in 0..offsets.len() - 1 {
        offsets[b + 1] += offsets[b];
    }
    let mut next = offsets.clone();
    let mut listed = vec![0u32; *offsets.last().expect("a bin") as usize];
    for (w, well) in wells.iter().enumerate() {
        visit(well, &mut |b| {
            listed[next[b] as usize] = w as u32;
            next[b] += 1;
        });
    }
    Ok(Bins {
        edge: edge as u32,
        dims: nb.map(|n| n as u32),
        offsets,
        wells: listed,
    })
}

/// Refuses bins listing `entries` wells in all, which their 32-bit offsets do not hold.
///
/// Errors: [`VoxelError::Capacity`] past `u32::MAX`.
fn ensure_binned_fits(entries: u64) -> Result<(), VoxelError> {
    if entries > u64::from(u32::MAX) {
        return Err(VoxelError::Capacity {
            what: "wells listed in the bins of the balls",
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

    #[test]
    fn bins_of_balls_of_a_voxel_take_at_most_one_bin_per_8_voxels() {
        // Boxes of 1 to 3 voxels, one at every fifth voxel of a grid of 40^3 voxels: the bins
        // stay at least 2 voxels wide, and each lists the wells whose boxes meet it.
        let dims = [40usize; 3];
        let mut wells = Vec::new();
        for k in (0..40).step_by(5) {
            for j in (0..40).step_by(5) {
                for i in (0..40).step_by(5) {
                    let size = [1 + (i % 3) as u32, 1 + (j % 3) as u32, 1];
                    wells.push(Well {
                        terminal: wells.len() as u32,
                        node: 0,
                        conductance: 1.0,
                        weight: 1.0,
                        total: 1.0,
                        origin: [i as u32, j as u32, k as u32],
                        size,
                        rows: 0,
                        samples: 0,
                    });
                }
            }
        }
        let bins = bins(dims, &wells).unwrap();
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
        let tissue = vec![1.0; grid.len()];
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
