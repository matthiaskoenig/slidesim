//! The arrays of a transport plan on a CUDA device ([`super::cuda`], `kernels/transport.cu`), its
//! cells in a slot per voxel of the grid and per node: the tissue faces follow from the grid.
//!
//! A tissue cell's slot is its voxel's index, a node's the number of voxels plus its index; a
//! voxel that is no cell keeps an empty slot. Each slot has a byte of its level (the low five
//! bits) and of the tissue faces towards `+x`, `+y` and `+z` of its voxel ([`face_bit`]), so a
//! cell finds its neighbours by the grid's strides, and each tissue face keeps its signed flow
//! and its flux (from the lower voxel to the upper one) at its lower voxel, one array per axis:
//! no index of a cell, no row of links; a face's level's cells and the cells below them compute
//! the fluxes of their faces towards `+d` of the level. The other faces (the edges, the explicit
//! faces) and the boundary faces keep their cells, and the cells with any of them (the linked
//! cells: the nodes and the tissue cells with a bead link) a compressed row of links to them. The
//! well links keep nothing: a voxel finds its wells in the bins of the balls, a node in the wells
//! of each node ([`super::plan::PlanWells`]), and both compute a link's flux from the balls and
//! the pressures.
//!
//! A cell sums its faces of a level in the order of the plan's row: its tissue faces towards
//! `-z`, `-y`, `-x`, `+x`, `+y` and `+z` (the order of their lower voxels and axes, the plan's
//! order), its edges, its well links, then its boundary faces.
//!
//! The cells of each level are listed apart: the plain cells (the tissue cells without an
//! explicit link or a boundary face) by their voxels, those without a face or well link of the
//! level above first, so the cells below a level (whose registers its faces fill) are the end of
//! the level below; the linked cells with their rows, those a thread sums first, then those of
//! more than [`TRANSPORT_LONG_ROW`] links (well links included), a block each; and the linked
//! cells below each level alike.

use rayon::prelude::*;

use super::plan::{FaceKind, NONE, TransportPlan};
use crate::VoxelError;
use crate::cuda::{TRANSPORT_LONG_ROW, TRANSPORT_THREADS};

/// The bit of a link that marks the face's upwind cell, whose flux leaves the cell
/// (`kernels/transport.cu`'s `SIGN`): a face's index in the explicit flux array is below it.
pub(crate) const SIGN: u32 = 1 << 31;

/// The bits of a slot's byte that hold its level.
pub(crate) const LEVEL_BITS: u8 = 0x1f;

/// The bit of a slot's byte where its voxel has a tissue face towards `+d` (`d` 0, 1 or 2 for
/// x, y or z): the voxel and its neighbour there are cells.
pub(crate) fn face_bit(d: usize) -> u8 {
    0x20 << d
}

/// The most levels a graph of the device's base step holds: the events of the finer levels run
/// in a graph of at most this many levels (about 5100 kernels), launched once per interval of the
/// level above them, the coarser levels' events launched one by one; the graphs of all 17 levels
/// of a base step would take some 4.5 GB of device memory.
pub(crate) const GRAPH_LEVELS: u32 = 9;

/// The links of a cell to its faces of its own level and of the level above, each the number of
/// its tissue faces, of its explicit links (edges and boundary faces) and of its well links.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Lengths {
    /// The tissue faces of its own level.
    pub(crate) own_tissue: u32,
    /// The explicit links of its own level.
    pub(crate) own_explicit: u32,
    /// The well links of its own level.
    pub(crate) own_wells: u64,
    /// The tissue faces of the level above.
    pub(crate) fine_tissue: u32,
    /// The explicit links of the level above.
    pub(crate) fine_explicit: u32,
    /// The well links of the level above.
    pub(crate) fine_wells: u64,
}

impl Lengths {
    /// The links of cell `c` of `plan` with its levels (a cell's faces are of its level or of
    /// the level above, as the levels of neighbours differ by at most one).
    pub(crate) fn of(plan: &TransportPlan, c: usize) -> Lengths {
        let levels = &plan.levels;
        let l = levels.cell[c];
        let mut lengths = Lengths::default();
        for &f in &plan.links[plan.offsets[c]..plan.offsets[c + 1]] {
            let f = f as usize;
            let fine = levels.face[f] > l;
            let tissue = f < plan.tissue_faces;
            *match (fine, tissue) {
                (false, true) => &mut lengths.own_tissue,
                (false, false) => &mut lengths.own_explicit,
                (true, true) => &mut lengths.fine_tissue,
                (true, false) => &mut lengths.fine_explicit,
            } += 1;
        }
        plan.well_links_of(c, |link, node| {
            if levels.cell[plan.other_cell(&link, node) as usize] > l {
                lengths.fine_wells += 1;
            } else {
                lengths.own_wells += 1;
            }
        });
        lengths
    }

    /// Whether the cell's row of its own level is long, a block's to sum.
    pub(crate) fn long_own(&self) -> bool {
        u64::from(self.own_tissue + self.own_explicit) + self.own_wells > TRANSPORT_LONG_ROW as u64
    }

    /// Whether the cell's row of the level above is long.
    pub(crate) fn long_fine(&self) -> bool {
        u64::from(self.fine_tissue + self.fine_explicit) + self.fine_wells
            > TRANSPORT_LONG_ROW as u64
    }

    /// Whether the cell has a face or a well link of the level above its own.
    pub(crate) fn below(&self) -> bool {
        u64::from(self.fine_tissue + self.fine_explicit) + self.fine_wells > 0
    }
}

/// The cells of a level on the device: its plain cells (and those below the level above), its
/// linked cells and the linked cells below it, as the kernels launch over them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct LevelCounts {
    /// The plain cells of the level.
    pub(crate) plain: u64,
    /// The plain cells of the level with a face of the level above.
    pub(crate) plain_below: u64,
    /// The linked cells of the level whose rows a thread sums.
    pub(crate) linked_short: u64,
    /// The linked cells of the level whose rows a block sums.
    pub(crate) linked_long: u64,
    /// The linked cells of the level below with a face of this level, whose rows a thread sums.
    pub(crate) below_short: u64,
    /// Those whose rows a block sums.
    pub(crate) below_long: u64,
}

impl LevelCounts {
    /// The cells of the level.
    pub(crate) fn cells(&self) -> u64 {
        self.plain + self.linked_short + self.linked_long
    }

    /// The blocks of the level's first stage: a block per [`TRANSPORT_THREADS`] plain cells and
    /// per as many linked cells of short rows, one per linked cell of a long row.
    pub(crate) fn blocks(&self) -> u64 {
        let threads = u64::from(TRANSPORT_THREADS);
        self.plain.div_ceil(threads) + self.linked_short.div_ceil(threads) + self.linked_long
    }
}

/// The cells of each level of `plan` on the device ([`LevelCounts`], from level 0 to its highest),
/// and the explicit links of the cells' own levels and of the levels above, counted over the cells
/// on the threads of the rayon pool.
pub(crate) fn level_counts(plan: &TransportPlan) -> (Vec<LevelCounts>, [u64; 2]) {
    let count = usize::from(plan.levels.max) + 1;
    let empty = || (vec![LevelCounts::default(); count], [0u64; 2]);
    (0..plan.cells())
        .into_par_iter()
        .fold(empty, |(mut levels, mut links), c| {
            let l = usize::from(plan.levels.cell[c]);
            let lengths = Lengths::of(plan, c);
            links[0] += u64::from(lengths.own_explicit);
            links[1] += u64::from(lengths.fine_explicit);
            let linked = c >= plan.tissue_cells || plan.linked(c);
            let level = &mut levels[l];
            if !linked {
                level.plain += 1;
                level.plain_below += u64::from(lengths.below());
            } else {
                if lengths.long_own() {
                    level.linked_long += 1;
                } else {
                    level.linked_short += 1;
                }
                if lengths.below() {
                    let above = &mut levels[l + 1];
                    if lengths.long_fine() {
                        above.below_long += 1;
                    } else {
                        above.below_short += 1;
                    }
                }
            }
            (levels, links)
        })
        .reduce(empty, |(mut a, la), (b, lb)| {
            for (a, b) in a.iter_mut().zip(&b) {
                a.plain += b.plain;
                a.plain_below += b.plain_below;
                a.linked_short += b.linked_short;
                a.linked_long += b.linked_long;
                a.below_short += b.below_short;
                a.below_long += b.below_long;
            }
            (a, [la[0] + lb[0], la[1] + lb[1]])
        })
}

/// An event of a base step: the start or the end of an interval of a level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Event {
    /// Whether it is the interval's end.
    pub(crate) end: bool,
    /// The level.
    pub(crate) level: u32,
    /// The substep of the finest level the event is at.
    pub(crate) s: u64,
}

/// The events of a base step of `max` levels above level 0 in the order of the CPU's step: at
/// each substep boundary `s`, the ends of the levels whose interval ends there from the finest
/// down, then the starts of those whose interval starts there from the coarsest up.
pub(crate) fn events(max: u32) -> Vec<Event> {
    let last = 1u64 << max;
    let mut events = Vec::new();
    for s in 0..=last {
        let lowest = max - s.trailing_zeros().min(max);
        if s > 0 {
            events.extend((lowest..=max).rev().map(|level| Event {
                end: true,
                level,
                s,
            }));
        }
        if s < last {
            events.extend((lowest..=max).map(|level| Event {
                end: false,
                level,
                s,
            }));
        }
    }
    events
}

/// The first level whose events a graph holds for a base step of `max` levels above level 0:
/// 0 where all fit [`GRAPH_LEVELS`], else the levels from it to `max` are the graph's.
pub(crate) fn graph_level(max: u32) -> u32 {
    (max + 1).saturating_sub(GRAPH_LEVELS)
}

/// The events of `events` (a base step's, [`events`], of `max` levels above level 0) a graph
/// holds: all of them where the graph's first level ([`graph_level`]) is 0, else those between
/// the start and the end of the first interval of the level above the graph's first, two
/// intervals of its first level; each further interval of that level repeats them, the substeps
/// and the events moved on.
pub(crate) fn graph_events(events: &[Event], max: u32) -> std::ops::Range<usize> {
    let first = graph_level(max);
    if first == 0 {
        return 0..events.len();
    }
    let above = first - 1;
    let start = (events.iter())
        .position(|e| e.level == above && !e.end)
        .expect("a base step starts every level's interval");
    let end = (events.iter())
        .position(|e| e.level == above && e.end)
        .expect("a base step ends every level's interval");
    start + 1..end
}

/// The kernels a base step of `max` levels launches at the event `event`, its levels' cells
/// `levels` ([`level_counts`]): none for a level without cells; at a start the faces' fluxes,
/// and the predictions where the level is below the finest or the level below starts here too
/// with cells below this one; at an end the first stage, the faces' fluxes and the update.
pub(crate) fn launches(event: &Event, max: u32, levels: &[LevelCounts]) -> u64 {
    let l = event.level as usize;
    let level = &levels[l];
    if level.cells() == 0 {
        return 0;
    }
    if event.end {
        return 3;
    }
    let below =
        event.level > 0 && (levels[l - 1].plain_below + level.below_short + level.below_long) > 0;
    let starts = event.level > 0 && event.s.is_multiple_of(1u64 << (max - event.level + 1));
    1 + u64::from(event.level < max || (starts && below))
}

/// The kernels of the graph of a base step of `max` levels above level 0 with the cells
/// `levels` ([`launches`] over [`graph_events`]).
pub(crate) fn graph_nodes(max: u32, levels: &[LevelCounts]) -> u64 {
    let events = events(max);
    let range = graph_events(&events, max);
    (events[range].iter())
        .map(|e| launches(e, max, levels))
        .sum()
}

/// The most kernels the graph of a base step of at most `max` levels above level 0 holds,
/// whatever its cells: five per interval of each level it holds (two at its start, three at its
/// end), for a whole base step of `max + 1` levels or for two intervals of the first of
/// [`GRAPH_LEVELS`] levels.
pub(crate) fn graph_nodes_bound(max: u32) -> u64 {
    let levels = (max + 1).min(GRAPH_LEVELS);
    let intervals = (1u64 << levels) - 1;
    if max + 1 > GRAPH_LEVELS {
        10 * intervals
    } else {
        5 * intervals
    }
}

/// The indices of `keys` ordered by their keys, each below `buckets`, those of a key in their
/// order (a counting sort), and where each key's indices start, and their end. Keys at or above
/// `buckets` are left out.
fn by_key(keys: &[u8], buckets: usize) -> (Vec<u32>, Vec<u32>) {
    let mut start = vec![0u32; buckets + 1];
    for &key in keys {
        if usize::from(key) < buckets {
            start[usize::from(key) + 1] += 1;
        }
    }
    for k in 0..buckets {
        start[k + 1] += start[k];
    }
    let mut next = start.clone();
    let mut order = vec![0u32; start[buckets] as usize];
    for (i, &key) in keys.iter().enumerate() {
        if usize::from(key) < buckets {
            let at = &mut next[usize::from(key)];
            order[*at as usize] = i as u32;
            *at += 1;
        }
    }
    (order, start)
}

/// The cells of the chunks the rows are built in, on the threads of the rayon pool.
const ROW_CHUNK: usize = 1 << 16;

/// The rows of `cells` over their links, `row(c, links)` pushing the links of cell `c`: the
/// offsets of each row and the links, built by chunks of cells on the threads of the rayon pool
/// and joined in their order.
fn rows(cells: &[u32], row: impl Fn(usize, &mut Vec<u32>) + Sync) -> (Vec<u32>, Vec<u32>) {
    let parts: Vec<(Vec<u32>, Vec<u32>)> = (cells.par_chunks(ROW_CHUNK))
        .map(|chunk| {
            let (mut ends, mut links) = (Vec::with_capacity(chunk.len()), Vec::new());
            for &c in chunk {
                row(c as usize, &mut links);
                ends.push(links.len() as u32);
            }
            (ends, links)
        })
        .collect();
    let total = parts.iter().map(|(_, links)| links.len()).sum();
    let (mut offsets, mut links) = (
        Vec::with_capacity(cells.len() + 1),
        Vec::with_capacity(total),
    );
    offsets.push(0u32);
    for (ends, part) in parts {
        let base = links.len() as u32;
        offsets.extend(ends.into_iter().map(|end| base + end));
        links.extend(part);
    }
    (offsets, links)
}

/// The slot of each cell of `plan` (its voxel for a tissue cell, the number of voxels plus its
/// index for a node), from the voxel of each tissue cell: 4 bytes per tissue cell while the
/// transport is built.
pub(crate) struct Slots {
    /// The number of voxels.
    voxels: u32,
    /// The voxel of each tissue cell, by cell.
    voxel_of: Vec<u32>,
}

impl Slots {
    /// The slots of the cells of `plan`.
    ///
    /// Errors: [`VoxelError::Capacity`] for more voxels and nodes than a 32-bit slot holds.
    pub(crate) fn new(plan: &TransportPlan) -> Result<Slots, VoxelError> {
        let voxels = plan.voxel_cell.len();
        let all = voxels as u64 + (plan.cells() - plan.tissue_cells) as u64;
        if all >= u64::from(NONE) {
            return Err(VoxelError::Capacity {
                what: "voxels and nodes of a transport on a CUDA device",
                count: all,
                limit: u64::from(NONE),
                within: "a 32-bit slot holds",
            });
        }
        // The tissue cells are numbered in the voxels' order.
        let voxel_of: Vec<u32> = (plan.voxel_cell.par_iter().enumerate())
            .filter(|&(_, &c)| c != NONE)
            .map(|(v, _)| v as u32)
            .collect();
        assert_eq!(voxel_of.len(), plan.tissue_cells, "a voxel per tissue cell");
        Ok(Slots {
            voxels: voxels as u32,
            voxel_of,
        })
    }

    /// The slot of the cell `c`.
    pub(crate) fn of(&self, c: u32) -> u32 {
        match self.voxel_of.get(c as usize) {
            Some(&v) => v,
            None => self.voxels + (c - self.voxel_of.len() as u32),
        }
    }
}

/// The arrays of a plan in the device's order (the module's docs): the explicit faces grouped by
/// level and kind, the boundary faces by level, the plain and the linked cells by level, the
/// linked cells' rows over their explicit links. A range of each level is `start[l]..start[l +
/// 1]`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Layout {
    /// The highest level.
    pub(crate) max: u32,
    /// The plan's index of each explicit face (an edge), by level, then kind, then the plan's
    /// order.
    pub(crate) faces: Vec<u32>,
    /// Where each level's explicit faces start in `faces`, and their end.
    pub(crate) face_start: Vec<u32>,
    /// The plan's index of each boundary face, by level, then the plan's order.
    pub(crate) bounds: Vec<u32>,
    /// Where each level's boundary faces start in `bounds`, and their end.
    pub(crate) bound_start: Vec<u32>,
    /// The voxels of the plain cells by level, each level's cells without a face of the level
    /// above first, ascending.
    pub(crate) plain: Vec<u32>,
    /// Where each level's plain cells start in `plain`, and their end.
    pub(crate) plain_start: Vec<u32>,
    /// Where each level's plain cells with a face of the level above start in `plain`.
    pub(crate) plain_below: Vec<u32>,
    /// The slots of the linked cells by level, each level's short rows, then its long rows.
    pub(crate) linked: Vec<u32>,
    /// Where each level's linked cells start in `linked`, and their end.
    pub(crate) linked_start: Vec<u32>,
    /// Where each level's linked cells of long rows start in `linked`.
    pub(crate) linked_long: Vec<u32>,
    /// The row of each cell of `linked` over `own_links`: its explicit links of its own level.
    pub(crate) own_offsets: Vec<u32>,
    /// The explicit links of the linked cells of their own level, in the order of the plan's
    /// rows: a face's index in the explicit flux array (the explicit faces, then the boundary
    /// faces), with [`SIGN`] where the cell is its upwind cell.
    pub(crate) own_links: Vec<u32>,
    /// The slots of the linked cells with a face of the level above their own, by that level,
    /// each level's short rows, then its long rows.
    pub(crate) below: Vec<u32>,
    /// Where the linked cells below each level start in `below`, and their end (none below level
    /// 0).
    pub(crate) below_start: Vec<u32>,
    /// Where the linked cells of long rows below each level start in `below`.
    pub(crate) below_long: Vec<u32>,
    /// The row of each cell of `below` over `fine_links`: its explicit links of the level above
    /// its own.
    pub(crate) fine_offsets: Vec<u32>,
    /// The explicit links of the cells below of the level above their own, as `own_links`.
    pub(crate) fine_links: Vec<u32>,
    /// Where each level's blocks start among the sums of the compensation's amount, and their
    /// end ([`LevelCounts::blocks`]).
    pub(crate) block_start: Vec<u32>,
}

impl Layout {
    /// The layout of `plan` with its levels (at most [`super::cuda::LEVELS_LIMIT`]), its orders by
    /// counting sorts and its rows built on the threads of the rayon pool, the same whatever
    /// their number; `slots` those of [`Slots::new`].
    ///
    /// Errors: [`VoxelError::Capacity`] for more explicit faces and boundary faces than a link
    /// holds (2^31).
    pub(crate) fn new(plan: &TransportPlan, slots: &Slots) -> Result<Layout, VoxelError> {
        let levels = &plan.levels;
        let max = usize::from(levels.max);
        let n_faces = plan.faces.len();
        let tissue_faces = plan.tissue_faces;
        let explicit = n_faces - tissue_faces + plan.boundary_faces.len();
        if explicit as u64 >= u64::from(SIGN) {
            return Err(VoxelError::Capacity {
                what: "edges and boundary faces of a transport on a CUDA device",
                count: explicit as u64,
                limit: u64::from(SIGN),
                within: "a link holds (a 31-bit index and the sign bit)",
            });
        }
        // The explicit faces by level, then kind; the boundary faces by level. Within the
        // levels' limit a key fits a byte.
        const _: () = assert!((super::cuda::LEVELS_LIMIT as usize + 1) * FaceKind::COUNT <= 256);
        let keys: Vec<u8> = (plan.faces[tissue_faces..].par_iter().enumerate())
            .map(|(i, face)| {
                levels.face[tissue_faces + i] * FaceKind::COUNT as u8 + face.kind as u8
            })
            .collect();
        let (order, kind_start) = by_key(&keys, (max + 1) * FaceKind::COUNT);
        let faces: Vec<u32> = order.iter().map(|&i| (tissue_faces as u32) + i).collect();
        let face_start: Vec<u32> = (0..=max + 1)
            .map(|l| kind_start[l * FaceKind::COUNT])
            .collect();
        let (bounds, bound_start) = by_key(&levels.face[n_faces..], max + 1);
        // The index of each explicit face (then each boundary face) in the explicit flux array.
        let n_explicit = faces.len();
        let mut at = vec![0u32; explicit];
        for (i, &f) in faces.iter().enumerate() {
            at[f as usize - tissue_faces] = i as u32;
        }
        for (i, &b) in bounds.iter().enumerate() {
            at[n_explicit + b as usize] = (n_explicit + i) as u32;
        }

        // The plain cells by voxel: by level, those without a face of the level above first;
        // every other voxel (no cell, or a linked cell) left out.
        let out = (2 * (max + 1)) as u8;
        let keys: Vec<u8> = (plan.voxel_cell.par_iter())
            .map(|&c| {
                if c == NONE || plan.linked(c as usize) {
                    return out;
                }
                let lengths = Lengths::of(plan, c as usize);
                2 * levels.cell[c as usize] + u8::from(lengths.below())
            })
            .collect();
        let (plain, plain_ranges) = by_key(&keys, usize::from(out));
        drop(keys);
        let even = |ranges: &[u32]| (0..=max + 1).map(|l| ranges[2 * l]).collect::<Vec<u32>>();
        let odd = |ranges: &[u32]| (0..=max).map(|l| ranges[2 * l + 1]).collect::<Vec<u32>>();
        let (plain_start, plain_below) = (even(&plain_ranges), odd(&plain_ranges));

        // The linked cells by level, then short rows before long ones; those with a face of the
        // level above alike, by that level (none above the highest level).
        let linked_cells: Vec<u32> = (0..plan.cells() as u32)
            .into_par_iter()
            .filter(|&c| c as usize >= plan.tissue_cells || plan.linked(c as usize))
            .collect();
        let lengths: Vec<Lengths> = (linked_cells.par_iter())
            .map(|&c| Lengths::of(plan, c as usize))
            .collect();
        let keys: Vec<u8> = (linked_cells.iter().zip(&lengths))
            .map(|(&c, lengths)| 2 * levels.cell[c as usize] + u8::from(lengths.long_own()))
            .collect();
        let (order, linked_ranges) = by_key(&keys, 2 * (max + 1));
        let linked_own: Vec<u32> = order.iter().map(|&i| linked_cells[i as usize]).collect();
        let below_of: Vec<usize> = (0..linked_cells.len())
            .filter(|&i| lengths[i].below())
            .collect();
        let keys: Vec<u8> = (below_of.iter())
            .map(|&i| {
                2 * (levels.cell[linked_cells[i] as usize] + 1) + u8::from(lengths[i].long_fine())
            })
            .collect();
        let (order, below_ranges) = by_key(&keys, 2 * (max + 1));
        let below_cells: Vec<u32> = (order.iter())
            .map(|&i| linked_cells[below_of[i as usize]])
            .collect();
        let (linked_start, linked_long) = (even(&linked_ranges), odd(&linked_ranges));
        let (below_start, below_long) = (even(&below_ranges), odd(&below_ranges));
        // The explicit links of cell `c` to its faces of level `l`, in the order of its row.
        let row = |c: usize, l: u8, links: &mut Vec<u32>| {
            for &f in &plan.links[plan.offsets[c]..plan.offsets[c + 1]] {
                let f = f as usize;
                if f < tissue_faces || levels.face[f] != l {
                    continue;
                }
                let upwind = f < n_faces && plan.faces[f].up as usize == c;
                links.push(at[f - tissue_faces] | if upwind { SIGN } else { 0 });
            }
        };
        let (own_offsets, own_links) = rows(&linked_own, |c, links| row(c, levels.cell[c], links));
        let (fine_offsets, fine_links) =
            rows(&below_cells, |c, links| row(c, levels.cell[c] + 1, links));
        let slot =
            |cells: Vec<u32>| -> Vec<u32> { cells.into_iter().map(|c| slots.of(c)).collect() };
        let mut block_start = vec![0u32; max + 2];
        let threads = TRANSPORT_THREADS;
        for l in 0..=max {
            let plain = plain_start[l + 1] - plain_start[l];
            let (short, long) = (
                linked_long[l] - linked_start[l],
                linked_start[l + 1] - linked_long[l],
            );
            block_start[l + 1] =
                block_start[l] + plain.div_ceil(threads) + short.div_ceil(threads) + long;
        }
        Ok(Layout {
            max: max as u32,
            faces,
            face_start,
            bounds,
            bound_start,
            plain,
            plain_start,
            plain_below,
            linked: slot(linked_own),
            linked_start,
            linked_long,
            own_offsets,
            own_links,
            below: slot(below_cells),
            below_start,
            below_long,
            fine_offsets,
            fine_links,
            block_start,
        })
    }

    /// The number of values of level `l` in the ranges `start`.
    pub(crate) fn count(start: &[u32], l: usize) -> u32 {
        start[l + 1] - start[l]
    }
}

/// The byte of each slot of `plan` ([`face_bit`], [`LEVEL_BITS`]): a cell's level, a voxel's
/// tissue faces towards `+x`, `+y` and `+z`; 0 for a voxel that is no cell. Computed one layer of
/// voxels at a time on the threads of the rayon pool.
pub(crate) fn slot_bytes(plan: &TransportPlan) -> Vec<u8> {
    let [nx, ny, _] = plan.dims;
    let layer = nx * ny;
    let stride = [1, nx, layer];
    let voxel_cell = &plan.voxel_cell;
    let level = &plan.levels.cell;
    let mut bytes = vec![0u8; voxel_cell.len()];
    if layer > 0 {
        (bytes.par_chunks_mut(layer).enumerate()).for_each(|(k, out)| {
            for (n, byte) in out.iter_mut().enumerate() {
                let v = k * layer + n;
                let c = voxel_cell[v];
                if c == NONE {
                    continue;
                }
                let ijk = [n % nx, n / nx, k];
                let mut b = level[c as usize];
                assert!(b <= LEVEL_BITS, "a level within the device's limit");
                for d in 0..3 {
                    if ijk[d] + 1 < plan.dims[d] && voxel_cell[v + stride[d]] != NONE {
                        b |= face_bit(d);
                    }
                }
                *byte = b;
            }
        });
    }
    bytes.extend_from_slice(&level[plan.tissue_cells..]);
    bytes
}

/// The flow of each tissue face of `plan` in um^3/s at its lower voxel, an array of all voxels
/// per axis (x, y, then z), rounded by `round`: positive where it runs from the lower voxel to the
/// upper one or is 0, negative (its sign set where it rounds to 0) where it runs the other way;
/// 0 where the voxel has no tissue face. The tissue faces are the plan's first, in the order of
/// their lower voxels and axes: filled one layer of voxels at a time on the threads of the rayon
/// pool, each from its first face.
///
/// Panics where the plan's tissue faces are not so (their number, or a face between other cells
/// than the voxel and its neighbour), which would give a face another's flow.
pub(crate) fn tissue_flows<R: Copy + Default + Send + Sync>(
    plan: &TransportPlan,
    round: impl Fn(f64) -> R + Sync,
) -> Vec<R> {
    let [nx, ny, nz] = plan.dims;
    let layer = nx * ny;
    let voxels = plan.voxel_cell.len();
    let stride = [1, nx, layer];
    let bytes_of = |v: usize, ijk: [usize; 3]| -> [bool; 3] {
        std::array::from_fn(|d| {
            plan.voxel_cell[v] != NONE
                && ijk[d] + 1 < plan.dims[d]
                && plan.voxel_cell[v + stride[d]] != NONE
        })
    };
    let ijk = |v: usize| [v % nx, (v / nx) % ny, v / layer];
    // The tissue faces of each layer, and where its first is.
    let counts: Vec<usize> = (0..nz)
        .into_par_iter()
        .map(|k| {
            (k * layer..(k + 1) * layer)
                .map(|v| bytes_of(v, ijk(v)).iter().filter(|&&b| b).count())
                .sum()
        })
        .collect();
    let mut first = Vec::with_capacity(nz);
    let mut total = 0;
    for count in counts {
        first.push(total);
        total += count;
    }
    assert_eq!(total, plan.tissue_faces, "the plan's tissue faces");
    let mut flows = vec![R::default(); 3 * voxels];
    if layer > 0 {
        let (x, rest) = flows.split_at_mut(voxels);
        let (y, z) = rest.split_at_mut(voxels);
        (x.par_chunks_mut(layer)
            .zip(y.par_chunks_mut(layer))
            .zip(z.par_chunks_mut(layer)))
        .enumerate()
        .for_each(|(k, ((x, y), z))| {
            let mut f = first[k];
            let out = [x, y, z];
            for v in k * layer..(k + 1) * layer {
                let n = v - k * layer;
                let has = bytes_of(v, ijk(v));
                for d in 0..3 {
                    if !has[d] {
                        continue;
                    }
                    let face = &plan.faces[f];
                    let low = plan.voxel_cell[v];
                    let high = plan.voxel_cell[v + stride[d]];
                    assert!(
                        (face.up, face.down) == (low, high) || (face.up, face.down) == (high, low),
                        "the plan's tissue face {f} is not that of voxel {v} along axis {d}"
                    );
                    let q = if face.up == low {
                        face.flow
                    } else {
                        -face.flow
                    };
                    out[d][n] = round(q);
                    f += 1;
                }
            }
        });
    }
    flows
}

#[cfg(test)]
mod tests {
    use contracts::{FieldSpec, VoxelOptions};

    use super::super::levels::{Group, groups};
    use super::*;
    use crate::transport::plan::tests::{block, plan};

    /// [`block`]'s plan of a field of porosity 0.5 and its diffusion, at the longest base step
    /// of 4 levels.
    fn block_plan() -> TransportPlan {
        let (problem, flow) = block();
        let field: FieldSpec = serde_json::from_str(
            r#"{"id": "u", "diffusion": 300.0, "porosity": 0.5, "advection": true}"#,
        )
        .unwrap();
        let plan = TransportPlan::new(&problem, &flow, &field, &VoxelOptions::default()).unwrap();
        let dt = plan.longest_dt(4);
        plan.with_dt(dt).unwrap()
    }

    /// The net flux into each cell of `group` over its links with the `fluxes` of the group's
    /// faces and boundary faces, as the CPU sums it.
    fn group_nets(group: &Group, fluxes: &[f64]) -> Vec<f64> {
        (0..group.cells.len())
            .map(|c| {
                let mut net = 0.0;
                for &f in &group.links[group.offsets[c]..group.offsets[c + 1]] {
                    let f = f as usize;
                    let q = fluxes[f];
                    net += if f >= group.faces.len() || group.faces[f].down as usize == c {
                        q
                    } else {
                        -q
                    };
                }
                net
            })
            .collect()
    }

    /// The device's arrays of `plan` the kernels read a cell's faces from.
    struct Device {
        /// The voxels along x, y, z.
        dims: [usize; 3],
        /// The byte of each slot.
        bytes: Vec<u8>,
        /// The signed flow of each tissue face at its lower voxel, per axis.
        tflow: Vec<f64>,
    }

    impl Device {
        fn of(plan: &TransportPlan) -> Device {
            Device {
                dims: plan.dims,
                bytes: slot_bytes(plan),
                tflow: tissue_flows(plan, |q| q),
            }
        }

        fn voxels(&self) -> usize {
            self.dims.iter().product()
        }

        fn stride(&self, d: usize) -> usize {
            [1, self.dims[0], self.dims[0] * self.dims[1]][d]
        }

        fn level(&self, c: usize) -> u8 {
            self.bytes[c] & LEVEL_BITS
        }

        /// The kernels' `tissue_face`: the face `i` of voxel `v` towards -z, -y, -x, +x, +y,
        /// +z, its axis, its lower voxel and the other voxel, where it is there.
        fn tissue_face(&self, v: usize, i: usize) -> Option<(usize, usize, usize)> {
            let d = if i < 3 { 2 - i } else { i - 3 };
            let s = self.stride(d);
            if i < 3 {
                let w = v.checked_sub(s)?;
                (self.bytes[w] & face_bit(d) != 0).then_some((d, w, w))
            } else {
                (self.bytes[v] & face_bit(d) != 0).then_some((d, v, v + s))
            }
        }

        /// The kernels' net flux into the slot `c` over its tissue faces of level `t` with the
        /// fluxes `tflux` (from the lower voxel to the upper one), then its explicit links `links`
        /// with the fluxes `flux` (the boundary faces' from `bound_at`) and its well links' fluxes
        /// into it `wells`, in order: the edges, the well links, the boundary faces.
        fn net(
            &self,
            c: usize,
            t: u8,
            tflux: &[f64],
            (links, bound_at): (&[u32], u32),
            flux: &[f64],
            wells: &[f64],
        ) -> f64 {
            let mut sum = 0.0;
            if c < self.voxels() {
                for i in 0..6 {
                    let Some((d, low, other)) = self.tissue_face(c, i) else {
                        continue;
                    };
                    if self.level(c).max(self.level(other)) != t {
                        continue;
                    }
                    let at = d * self.voxels() + low;
                    sum += if c == low { -tflux[at] } else { tflux[at] };
                }
            }
            let split = links.partition_point(|&link| link & !SIGN < bound_at);
            for &link in &links[..split] {
                let q = flux[(link & !SIGN) as usize];
                sum += if link & SIGN != 0 { -q } else { q };
            }
            for &q in wells {
                sum += q;
            }
            for &link in &links[split..] {
                let q = flux[(link & !SIGN) as usize];
                sum += if link & SIGN != 0 { -q } else { q };
            }
            sum
        }
    }

    /// Asserts that each cell of `plan` sums the fluxes of its faces of each level on the device
    /// as the CPU's groups do, to the bit, with fluxes of distinct powers of two; that each tissue
    /// face of a level is computed once, by its lower voxel (a cell of the level or below it),
    /// with the plan's cells and far cell; and that the counts of the layout are those of
    /// [`level_counts`].
    fn rows_sum_as_the_cpu(plan: &TransportPlan) {
        let levels = &plan.levels;
        let slots = Slots::new(plan).unwrap();
        let layout = Layout::new(plan, &slots).unwrap();
        let device = Device::of(plan);
        let voxels = device.voxels();
        let n_faces = plan.faces.len();
        // The well links in the order of the wells and their voxels, each with its index there.
        let mut wells = Vec::new();
        if let Some(w) = &plan.wells {
            for well in 0..w.wells.len() {
                w.of_well(well, &plan.tissue, |link| wells.push(link));
            }
        }
        let index: std::collections::HashMap<(u32, u32), usize> = (wells.iter().enumerate())
            .map(|(k, link)| ((link.well, link.voxel), k))
            .collect();
        let n_wells = wells.len();
        let all = n_faces + n_wells + plan.boundary_faces.len();
        let plan_flux: Vec<f64> = (0..all).map(|f| 2f64.powi(f as i32 % 1000)).collect();
        // The fluxes into the cell `c` of its well links of level `t`, in the order of its row.
        let well_nets = |c: usize, t: u8| -> Vec<f64> {
            let mut nets = Vec::new();
            plan.well_links_of(c, |link, node| {
                let other = plan.other_cell(&link, node) as usize;
                if levels.cell[c].max(levels.cell[other]) == t {
                    let k = index[&(link.well, link.voxel)];
                    nets.push(link.flux_into(node, plan_flux[n_faces + k]));
                }
            });
            nets
        };
        // The voxel of each tissue cell.
        let mut voxel_of = vec![0usize; plan.tissue_cells];
        for (v, &c) in plan.voxel_cell.iter().enumerate() {
            if c != NONE {
                voxel_of[c as usize] = v;
            }
        }
        let slot = |c: u32| -> usize {
            if (c as usize) < plan.tissue_cells {
                voxel_of[c as usize]
            } else {
                voxels + c as usize - plan.tissue_cells
            }
        };
        // The device's fluxes: the tissue faces' at their lower voxels, from the lower voxel to
        // the upper one, the explicit faces' by level and kind, then the boundary faces'.
        let mut tflux = vec![0.0; 3 * voxels];
        for (f, face) in plan.faces[..plan.tissue_faces].iter().enumerate() {
            let d = face.kind as usize;
            let low = slot(face.up).min(slot(face.down));
            // The kernels' orientation and far voxel of the face.
            let at = d * voxels + low;
            let back = device.tflow[at].is_sign_negative();
            tflux[at] = if back { -plan_flux[f] } else { plan_flux[f] };
            let s = device.stride(d);
            let (up, down) = if back { (low + s, low) } else { (low, low + s) };
            assert_eq!((up, down), (slot(face.up), slot(face.down)), "face {f}");
            let far = if device.tflow[at] == 0.0 {
                None
            } else if back {
                (device.bytes[low + s] & face_bit(d) != 0).then_some(low + 2 * s)
            } else {
                (low >= s && device.bytes[low - s] & face_bit(d) != 0).then(|| low - s)
            };
            let expected = (face.far != NONE).then(|| slot(face.far));
            assert_eq!(far, expected, "face {f}");
        }
        let n_explicit = layout.faces.len();
        let mut flux = vec![0.0; n_explicit + plan.boundary_faces.len()];
        for (i, &f) in layout.faces.iter().enumerate() {
            flux[i] = plan_flux[f as usize];
        }
        for (i, &b) in layout.bounds.iter().enumerate() {
            flux[n_explicit + i] = plan_flux[n_faces + n_wells + b as usize];
        }
        let (counts, _) = level_counts(plan);
        for (l, group) in groups(plan, levels).unwrap().iter().enumerate() {
            let range = |start: &[u32]| start[l] as usize..start[l + 1] as usize;
            // The group's fluxes: its faces' in the plan's order, its well links' in theirs, then
            // its boundary faces'.
            let mut of_group: Vec<usize> = (0..n_faces)
                .filter(|&f| usize::from(levels.face[f]) == l)
                .collect();
            of_group.extend((wells.iter().enumerate()).filter_map(|(k, link)| {
                let (node, voxel) = plan.link_cells(link);
                let level = levels.cell[node as usize].max(levels.cell[voxel as usize]);
                (usize::from(level) == l).then_some(n_faces + k)
            }));
            let mut fluxes: Vec<f64> = of_group.iter().map(|&f| plan_flux[f]).collect();
            fluxes.extend(
                group
                    .boundary_index
                    .iter()
                    .map(|&b| plan_flux[n_faces + n_wells + b as usize]),
            );
            let nets = group_nets(group, &fluxes);
            let net_of = |c: u32| nets[group.cells.binary_search(&c).unwrap()];
            let cell_of = |s: usize| -> u32 {
                if s < voxels {
                    plan.voxel_cell[s]
                } else {
                    (plan.tissue_cells + s - voxels) as u32
                }
            };
            let level = l as u8;
            // The plain cells of the level, then those below the level above.
            let bound_at = n_explicit as u32;
            for &v in &layout.plain[range(&layout.plain_start)] {
                let c = cell_of(v as usize);
                assert_eq!(levels.cell[c as usize], level);
                let wells = well_nets(c as usize, level);
                let net = device.net(v as usize, level, &tflux, (&[], bound_at), &flux, &wells);
                assert_eq!(net, net_of(c), "level {l}, plain cell {c}");
            }
            if l > 0 {
                let below = layout.plain_below[l - 1] as usize..layout.plain_start[l] as usize;
                for &v in &layout.plain[below] {
                    let c = cell_of(v as usize);
                    let wells = well_nets(c as usize, level);
                    let net = device.net(v as usize, level, &tflux, (&[], bound_at), &flux, &wells);
                    assert_eq!(net, net_of(c), "level {l}, plain cell {c} below");
                }
            }
            // The linked cells of the level and below it, with their rows.
            for (o, &s) in layout.linked[range(&layout.linked_start)]
                .iter()
                .enumerate()
            {
                let o = layout.linked_start[l] as usize + o;
                let links = &layout.own_links
                    [layout.own_offsets[o] as usize..layout.own_offsets[o + 1] as usize];
                let wells = well_nets(cell_of(s as usize) as usize, level);
                let net = device.net(s as usize, level, &tflux, (links, bound_at), &flux, &wells);
                assert_eq!(net, net_of(cell_of(s as usize)), "level {l}, slot {s}");
            }
            for (j, &s) in layout.below[range(&layout.below_start)].iter().enumerate() {
                let j = layout.below_start[l] as usize + j;
                let links = &layout.fine_links
                    [layout.fine_offsets[j] as usize..layout.fine_offsets[j + 1] as usize];
                let wells = well_nets(cell_of(s as usize) as usize, level);
                let net = device.net(s as usize, level, &tflux, (links, bound_at), &flux, &wells);
                assert_eq!(
                    net,
                    net_of(cell_of(s as usize)),
                    "level {l}, slot {s} below"
                );
            }
            // Each tissue face of the level once, by its lower voxel, a cell of the level or
            // below it (the kernels' `tissue_flux`).
            let mut computed: Vec<(usize, usize)> = Vec::new();
            let mut lower = (layout.plain[range(&layout.plain_start)].iter())
                .chain(&layout.linked[range(&layout.linked_start)])
                .chain(&layout.below[range(&layout.below_start)])
                .copied()
                .collect::<Vec<u32>>();
            if l > 0 {
                lower.extend_from_slice(
                    &layout.plain
                        [layout.plain_below[l - 1] as usize..layout.plain_start[l] as usize],
                );
            }
            for v in lower {
                let v = v as usize;
                if v >= voxels {
                    continue;
                }
                for i in 3..6 {
                    let Some((d, low, other)) = device.tissue_face(v, i) else {
                        continue;
                    };
                    if device.level(low).max(device.level(other)) == level {
                        computed.push((d, low));
                    }
                }
            }
            computed.sort_unstable();
            let mut expected: Vec<(usize, usize)> = (plan.faces[..plan.tissue_faces].iter())
                .enumerate()
                .filter(|&(f, _)| usize::from(levels.face[f]) == l)
                .map(|(_, face)| (face.kind as usize, slot(face.up).min(slot(face.down))))
                .collect();
            expected.sort_unstable();
            assert_eq!(computed, expected, "level {l}");
            // The counts of the layout.
            let c = counts[l];
            assert_eq!(c.plain, u64::from(Layout::count(&layout.plain_start, l)));
            assert_eq!(
                c.plain_below,
                u64::from(layout.plain_start[l + 1] - layout.plain_below[l])
            );
            assert_eq!(
                c.linked_short,
                u64::from(layout.linked_long[l] - layout.linked_start[l])
            );
            assert_eq!(
                c.below_short,
                u64::from(layout.below_long[l] - layout.below_start[l])
            );
            assert_eq!(
                c.blocks(),
                u64::from(Layout::count(&layout.block_start, l)),
                "level {l}"
            );
        }
        assert_eq!(
            layout.own_links.len() + layout.fine_links.len(),
            plan.links
                .iter()
                .filter(|&&f| f as usize >= plan.tissue_faces)
                .count()
        );
    }

    #[test]
    fn the_device_sums_each_cells_faces_as_the_cpus_groups() {
        // The line of voxels with a tree and its wells at 1.8 s (levels 0 to 3), and the block of
        // voxels with flows of every orientation over five levels.
        let line = plan(1.0, 1000.0).with_dt(1.8).unwrap();
        assert_eq!(line.levels.max, 3);
        rows_sum_as_the_cpu(&line);
        let block = block_plan();
        assert!(block.levels.max >= 2, "{:?}", block.levels.histogram());
        rows_sum_as_the_cpu(&block);
    }

    #[test]
    fn the_explicit_faces_of_a_level_are_grouped_by_kind() {
        // At 1.8 s: level 2 holds the root's edge, level 3 the edges at the bifurcation; the
        // tissue faces and the well links are no explicit faces.
        let plan = plan(1.0, 1000.0).with_dt(1.8).unwrap();
        let layout = Layout::new(&plan, &Slots::new(&plan).unwrap()).unwrap();
        let kinds: Vec<_> = (layout.faces.iter())
            .map(|&f| (plan.levels.face[f as usize], plan.faces[f as usize].kind))
            .collect();
        let mut sorted = kinds.clone();
        sorted.sort();
        assert_eq!(kinds, sorted);
        assert!(kinds.iter().all(|&(_, k)| k >= FaceKind::Edge));
        assert_eq!(layout.face_start, [0, 0, 0, 1, 4]);
    }

    #[test]
    fn a_base_step_has_the_events_of_the_cpus_step() {
        let short = |e: &Event| (e.end, e.level, e.s);
        assert_eq!(
            events(0).iter().map(short).collect::<Vec<_>>(),
            [(false, 0, 0), (true, 0, 1)]
        );
        assert_eq!(
            events(1).iter().map(short).collect::<Vec<_>>(),
            [
                (false, 0, 0),
                (false, 1, 0),
                (true, 1, 1),
                (false, 1, 1),
                (true, 1, 2),
                (true, 0, 2)
            ]
        );
        for max in 0..6 {
            assert_eq!(events(max).len(), 2 * ((1 << (max + 1)) - 1));
        }
    }

    #[test]
    #[should_panic(expected = "is not that of voxel 0 along axis 0")]
    fn tissue_faces_out_of_the_voxels_order_are_refused() {
        // The first voxel's faces along x and y swapped: each would take the other's flow.
        let mut plan = block_plan();
        plan.faces.swap(0, 1);
        tissue_flows(&plan, |q| q);
    }

    #[test]
    fn a_graph_holds_at_most_its_levels_and_its_bound_of_kernels() {
        // Every level with cells and cells below it: the kernels of the graph are at most the
        // bound, which a graph reaches at the finest levels of a base step of more levels.
        let full = LevelCounts {
            plain: 1,
            plain_below: 1,
            below_short: 1,
            ..LevelCounts::default()
        };
        for max in 0..=16u32 {
            let levels = vec![full; max as usize + 1];
            let nodes = graph_nodes(max, &levels);
            let events = events(max);
            let range = graph_events(&events, max);
            let first = graph_level(max);
            assert!(events[range.clone()].iter().all(|e| e.level >= first));
            assert!(max + 1 - first <= GRAPH_LEVELS);
            assert!(nodes <= graph_nodes_bound(max), "{max}: {nodes}");
            assert!(graph_nodes_bound(max) <= graph_nodes_bound(16));
        }
        assert_eq!(graph_nodes_bound(16), 10 * 511);
    }
}
