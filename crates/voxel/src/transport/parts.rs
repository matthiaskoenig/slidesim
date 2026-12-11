//! The CPU sweep cut into the parts of a partition ([`super::Transport::on_parts`]): the
//! reference of the sweeps of several cards, one rank per card on a [`HostExchange`], each rank's
//! blocks on it, a step of each the rule of [`super::passes`]. Its values equal the sweep of the
//! whole grid's bit for bit, and so do its amounts, its boundary totals and its compensation.
//!
//! A part holds the plan of the whole grid and, over all its cells, the values of its own tissue
//! cells (those of its layers along the partition's axis), of every node and of its halo, the
//! cells of its neighbours' layers next to its cuts. Its order is that of its own cells and every
//! node, each cell's depth from the upwind cells of the part alone
//! ([`SweepOrder::of_part_in_plan`]). What it reads of another part arrives across the cut:
//!
//! - the halo's values at the step's start, which the diffusion reads, at the step's begin;
//! - in each pass, the new values of the cells upwind of one of its own across a cut (the cut
//!   values), which a sweep reads as it reads its own cells' new values: they stand in `next` at
//!   the cells they are of, which the part never sweeps;
//! - in each pass, the sums of the segments of the balls ([`crate::wells::segments`]) whose links
//!   flow into their nodes and that the other parts' voxels hold: a node, which every part holds
//!   and sweeps alike, sums its own segments from their links and takes the others' sums received
//!   ([`super::sweep::LinkSums`]), all of them combined in the shape of every ball sum.
//!
//! A node upwind of no tissue (the venous tree) is read by no tissue cell and by no node upwind
//! of one: the parts sweep it once after the last pass, from the segment sums of its ball
//! gathered then.
//!
//! With the trees apart ([`Partition::trees_apart`]) where the plan takes them apart
//! ([`TransportPlan::trees_apart`]), a part's order is that of the trees apart over its own
//! tissue cells and every node ([`TreesApart::of_members`]): each pass sweeps the inflow trees'
//! nodes, then sums each of its tissue cells' in-flows from their nodes (the pass before the
//! tissue, [`sweep::links_before`]) and sweeps its tissue without the links; the draining trees'
//! nodes are those upwind of no tissue, swept once after the last pass. Each part holds the sums
//! of every tissue cell, its own among them, and its pass before the tissue asks each tissue cell
//! whether it is due: a pass costs the whole tissue's cells on every part, which the CPU's
//! reference of a partition takes for the simplicity of one index; a device holds its own part's
//! sums alone.
//!
//! The first pass of a step computes every cell of the part; a repeated pass only the cells one
//! of whose inputs changed in its bits, a value or a segment sum received or the new value of a
//! cell upwind in the part ([`Revisit`]): a cell whose inputs are the same gives its bits again.
//!
//! The booking follows the cells: a boundary face is booked by the part of its cell (a root, a
//! node's, by part 0), a brick of the grid by the part of its layers (the cuts sit at multiples of
//! the bricks' edge), the nodes' chunks by part 0; the transport's totals gather them. The
//! transport's readers read the values gathered from the parts after each step ([`Parts::u`]),
//! and a value set from outside reaches the parts before the next step.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use rayon::ThreadPool;
use rayon::prelude::*;

use super::PassStats;
use super::order::{Spatial, SweepOrder, TreesApart, tissue_parts};
use super::pass_loop::{Buffers, PartSweep, step_on_rank};
use super::plan::{NONE, TransportPlan};
use super::sweep::{self, Every, LinkSums, Visit};
use crate::VoxelError;
use crate::partition::{Exchange, Gathered, HostExchange, Partition, on_ranks};
use crate::reduce::{Accumulator, BRICK, Neumaier, brick_count, bricks, chunks};

/// The bytes of a value across a cut, an `f64`.
const VALUE_BYTES: usize = 8;

/// The bytes of a segment's sums across a cut, `[q, q u']`.
const SEGMENT_BYTES: usize = 2 * VALUE_BYTES;

/// What the parts of a partitioned sweep share: the plan, the pool, the partition and where the
/// values of each part are.
#[derive(Debug)]
struct Shared {
    /// The plan of the whole grid.
    plan: Arc<TransportPlan>,
    /// The pool the parts' sweeps run on.
    pool: Arc<ThreadPool>,
    /// The partition.
    partition: Partition,
    /// The part of each layer along the partition's axis.
    layer_parts: Vec<usize>,
    /// The voxels between two layers along the axis in the whole grid.
    stride: u64,
    /// The part of each tissue cell.
    tissue_part: Vec<u32>,
    /// Whether each node feeds no tissue ([`venous_nodes`]).
    venous: Vec<bool>,
    /// The segments of the balls that flow into their nodes and the parts holding them.
    layout: Layout,
    /// The cells that read each cell's new value.
    downwind: Downwind,
    /// Whether the parts sweep the trees apart ([`TreesApart`]): the partition's trees apart
    /// where the plan takes them apart.
    apart: bool,
}

impl Shared {
    /// Whether the cell `c` is the part `part`'s: one of its tissue cells, or a node.
    fn holds(&self, part: usize, c: usize) -> bool {
        c >= self.plan.tissue_cells || self.tissue_part[c] as usize == part
    }

    /// The part of the voxel `v` (its position in the whole grid).
    fn part_of_voxel(&self, v: u64) -> usize {
        let layers = self.layer_parts.len() as u64;
        self.layer_parts[(v / self.stride % layers) as usize]
    }
}

/// The segments of the balls' rows whose links flow into their nodes
/// ([`sweep::in_flow_segments`]), each held by the part of its voxels: what each part sends of
/// them, and where.
#[derive(Debug, Default)]
struct Layout {
    /// Where the segments of each well start among the segments, and the end of the last.
    first: Vec<usize>,
    /// The well of each segment.
    well: Vec<u32>,
    /// The slot of each segment among those its part sends of its kind ([`Layout::fed`] or
    /// [`Layout::venous`]): its sums at the bytes `SEGMENT_BYTES * slot` of the part's buffer.
    slot: Vec<u32>,
    /// The segments of each part of the balls whose nodes feed the tissue, in their order.
    fed: Vec<Vec<u32>>,
    /// The segments of each part of the balls whose nodes feed no tissue, in their order.
    venous: Vec<Vec<u32>>,
}

impl Layout {
    /// The segments of `shared`'s plan's balls and the parts holding them.
    fn of(shared: &Shared) -> Layout {
        let parts = shared.partition.parts();
        let mut layout = Layout {
            first: vec![0],
            fed: vec![Vec::new(); parts],
            venous: vec![Vec::new(); parts],
            ..Layout::default()
        };
        let plan = &*shared.plan;
        let Some(wells) = &plan.wells else {
            return layout;
        };
        for (w, well) in wells.wells.wells().iter().enumerate() {
            let venous = shared.venous[well.node as usize];
            // No segment is the part's own: the enumeration reads no value.
            sweep::in_flow_segments(
                plan,
                w,
                |_| false,
                |x| x,
                |_| 0.0,
                |segment| {
                    let p = shared.part_of_voxel(segment.voxel);
                    let list = if venous {
                        &mut layout.venous[p]
                    } else {
                        &mut layout.fed[p]
                    };
                    layout.slot.push(list.len() as u32);
                    list.push(layout.well.len() as u32);
                    layout.well.push(w as u32);
                },
            );
            layout.first.push(layout.well.len());
        }
        layout
    }
}

/// Whether each node of `plan` feeds no tissue: no flow runs from it into a tissue cell, over a
/// well link or through the nodes downwind of it (the venous tree; with no advection every node).
/// Visited against the plan's order, each node after the nodes downwind of it.
pub(crate) fn venous_nodes(plan: &TransportPlan) -> Vec<bool> {
    let tissue = plan.tissue_cells;
    let mut feeds = vec![false; plan.cells() - tissue];
    for &c in plan.order().cells().iter().rev() {
        let c = c as usize;
        if c < tissue {
            continue;
        }
        let mut fed = false;
        let (faces, _) = plan.row(c);
        for &f in faces {
            let face = &plan.faces[f as usize];
            if face.up as usize == c && face.flow > 0.0 {
                let down = face.down as usize;
                fed |= down < tissue || feeds[down - tissue];
            }
        }
        plan.well_links_of(c, |link, node| fed |= node && link.q > 0.0);
        feeds[c - tissue] = fed;
    }
    feeds.into_iter().map(|fed| !fed).collect()
}

/// The cells that read each cell's new value in a sweep: the cells its flows run into, over a
/// tissue face, an edge or a well link, in compressed rows.
#[derive(Debug, Default)]
struct Downwind {
    /// Where each cell's row starts in `cells`, and the end of the last.
    offsets: Vec<usize>,
    /// The cells of the rows.
    cells: Vec<u32>,
}

impl Downwind {
    /// The cells downwind of the cells of `plan`: of each face and well link the one its flow runs
    /// into, the row of the cell it runs from.
    fn of(plan: &TransportPlan) -> Downwind {
        let mut rows: Vec<Vec<u32>> = (0..plan.cells())
            .into_par_iter()
            .map(|c| {
                let mut row = Vec::new();
                let (faces, _) = plan.row(c);
                for &f in faces {
                    let face = &plan.faces[f as usize];
                    if face.up as usize == c && face.flow > 0.0 {
                        row.push(face.down);
                    }
                }
                plan.well_links_of(c, |link, node| {
                    // From the node into the voxel where q > 0, from the voxel into it where q < 0.
                    if (node && link.q > 0.0) || (!node && link.q < 0.0) {
                        row.push(plan.other_cell(&link, node));
                    }
                });
                row
            })
            .collect();
        let mut offsets = Vec::with_capacity(rows.len() + 1);
        offsets.push(0);
        for row in &rows {
            offsets.push(offsets[offsets.len() - 1] + row.len());
        }
        let cells = rows.iter_mut().flat_map(std::mem::take).collect();
        Downwind { offsets, cells }
    }

    /// The cells downwind of the cell `c`.
    fn of_cell(&self, c: usize) -> &[u32] {
        &self.cells[self.offsets[c]..self.offsets[c + 1]]
    }
}

/// The cells a repeated pass of a part computes: in the first pass of a step every one, in a
/// later one those stamped with the pass, a cell that reads a value received changed or a value of
/// its own part that changed in the pass (a cell none of whose inputs changed would give its bits
/// again).
struct Revisit<'a> {
    /// Whether every cell is due: the first pass of a step.
    all: bool,
    /// The pass.
    pass: u32,
    /// The part.
    part: usize,
    /// What the parts share.
    shared: &'a Shared,
    /// The last pass each cell is due in.
    stamps: &'a [AtomicU32],
}

impl Visit for Revisit<'_> {
    const TRACKS: bool = true;

    fn due(&self, c: usize) -> bool {
        self.all || self.stamps[c].load(Ordering::Relaxed) == self.pass
    }

    fn changed(&self, c: usize) {
        for &d in self.shared.downwind.of_cell(c) {
            if self.shared.holds(self.part, d as usize) {
                self.stamps[d as usize].store(self.pass, Ordering::Relaxed);
            }
        }
    }
}

/// The cells of the layer `layer` along the axis `axis` of `plan`'s grid, in the order of their
/// voxels.
fn layer_cells(plan: &TransportPlan, axis: usize, layer: usize) -> Vec<u32> {
    let [nx, ny, nz] = plan.dims;
    let mut cells = Vec::new();
    let mut at = |i: usize, j: usize, k: usize| {
        let c = plan.voxel_cell[i + nx * (j + ny * k)];
        if c != NONE {
            cells.push(c);
        }
    };
    match axis {
        0 => (0..nz).for_each(|k| (0..ny).for_each(|j| at(layer, j, k))),
        1 => (0..nz).for_each(|k| (0..nx).for_each(|i| at(i, layer, k))),
        _ => (0..ny).for_each(|j| (0..nx).for_each(|i| at(i, j, layer))),
    }
    cells
}

/// The cells of `cells` from which a tissue face's flow runs into a cell of the part `into`.
fn flowing_into(plan: &TransportPlan, tissue_part: &[u32], cells: &[u32], into: usize) -> Vec<u32> {
    (cells.iter().copied())
        .filter(|&c| {
            let (faces, _) = plan.row(c as usize);
            faces.iter().any(|&f| {
                let face = &plan.faces[f as usize];
                let down = face.down as usize;
                face.up == c
                    && face.flow > 0.0
                    && down < plan.tissue_cells
                    && tissue_part[down] as usize == into
            })
        })
        .collect()
}

/// The values of a part's cells that cross one of its cuts, both ways.
#[derive(Debug, Default)]
struct Route {
    /// The part's cells whose values it sends, in the order of their voxels.
    send: Vec<u32>,
    /// The neighbour's cells whose values it receives, in the order of their voxels.
    receive: Vec<u32>,
    /// The values sent.
    outgoing: Vec<u8>,
    /// The values received.
    incoming: Vec<u8>,
}

impl Route {
    /// The route of `send` and `receive`, its buffers sized.
    fn new(send: Vec<u32>, receive: Vec<u32>) -> Route {
        let (outgoing, incoming) = (
            vec![0; VALUE_BYTES * send.len()],
            vec![0; VALUE_BYTES * receive.len()],
        );
        Route {
            send,
            receive,
            outgoing,
            incoming,
        }
    }

    /// Writes the value `value(c)` of each cell sent into the outgoing bytes.
    fn pack(&mut self, value: impl Fn(usize) -> f64) {
        let (values, _) = self.outgoing.as_chunks_mut::<VALUE_BYTES>();
        for (bytes, &c) in values.iter_mut().zip(&self.send) {
            *bytes = value(c as usize).to_ne_bytes();
        }
    }

    /// Each cell received with its value received.
    fn received(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        let (values, _) = self.incoming.as_chunks::<VALUE_BYTES>();
        (self.receive.iter())
            .zip(values)
            .map(|(&c, &bytes)| (c as usize, f64::from_ne_bytes(bytes)))
    }
}

/// The sums `[q, q u']` of a segment of the bytes `bytes`.
fn read_sums(bytes: &[u8; SEGMENT_BYTES]) -> [f64; 2] {
    let (values, _) = bytes.as_chunks::<VALUE_BYTES>();
    [f64::from_ne_bytes(values[0]), f64::from_ne_bytes(values[1])]
}

/// A part's cells in wavefronts: the wavefront `d` is `cells[offsets[d]..offsets[d + 1]]`.
#[derive(Debug, Default)]
struct Fronts {
    /// The cells, wavefront after wavefront.
    cells: Vec<u32>,
    /// Where each wavefront starts in `cells`, and the end of the last.
    offsets: Vec<usize>,
}

impl Fronts {
    /// The cells of `order` that `keep` keeps, in its wavefronts, an empty one left out.
    fn of(order: &SweepOrder, keep: impl Fn(usize) -> bool) -> Fronts {
        let mut fronts = Fronts {
            cells: Vec::new(),
            offsets: vec![0],
        };
        for d in 0..order.depth() {
            let before = fronts.cells.len();
            let wavefront = order.wavefront(d).iter();
            fronts
                .cells
                .extend(wavefront.filter(|&&c| keep(c as usize)));
            if fronts.cells.len() > before {
                fronts.offsets.push(fronts.cells.len());
            }
        }
        fronts
    }

    /// The cells of the wavefronts `range` of `order`, an empty one left out.
    fn of_range(order: &SweepOrder, range: std::ops::Range<usize>) -> Fronts {
        let mut fronts = Fronts {
            cells: Vec::new(),
            offsets: vec![0],
        };
        for d in range {
            let wavefront = order.wavefront(d);
            if !wavefront.is_empty() {
                fronts.cells.extend_from_slice(wavefront);
                fronts.offsets.push(fronts.cells.len());
            }
        }
        fronts
    }

    /// The wavefronts in their order.
    fn iter(&self) -> impl Iterator<Item = &[u32]> {
        (self.offsets.windows(2)).map(|w| &self.cells[w[0]..w[1]])
    }
}

/// The links of a part: the ball segments its own summed from their links, the others' as
/// received; with the trees apart its tissue cells' in-flows from their nodes as the pass before
/// the tissue summed them.
struct PartSegments<'a> {
    /// The part.
    part: usize,
    /// Where the parts' voxels and segments are.
    shared: &'a Shared,
    /// The sums `[q, q u']` of each segment received.
    received: &'a [[f64; 2]],
    /// With the trees apart the in-flows `[q, q u']` of each tissue cell from its nodes, its own
    /// cells' summed in the pass before the tissue; `None` with the trees in the chain.
    links: Option<&'a [[f64; 2]]>,
}

impl LinkSums for PartSegments<'_> {
    fn own(&self, voxel: u64) -> bool {
        self.shared.part_of_voxel(voxel) == self.part
    }

    fn received(&self, well: usize, k: usize) -> [f64; 2] {
        self.received[self.shared.layout.first[well] + k]
    }

    fn links(&self, c: usize) -> Option<[f64; 2]> {
        self.links.map(|links| links[c])
    }
}

/// The boundaries' inflow during a step: its length in s and the inflow of each boundary at its
/// start and at its end.
#[derive(Debug, Default)]
struct Inflows {
    /// The step in s.
    h: f64,
    /// The inflow of each boundary at the step's start.
    start: Vec<f64>,
    /// The inflow of each boundary at the step's end.
    end: Vec<f64>,
}

/// A part of the CPU's partitioned sweep: the state of its cells and what crosses its cuts.
#[derive(Debug)]
pub(crate) struct CpuPart {
    /// The part.
    part: usize,
    /// What the parts share.
    shared: Arc<Shared>,
    /// The parts it shares a cut with, ascending.
    neighbours: Vec<usize>,
    /// Per neighbour the halo: its layer's cells and the neighbour's next to the cut, their
    /// values at the step's start.
    halo: Vec<Route>,
    /// Per neighbour the cut values: the cells of the layers next to the cut whose flow runs
    /// across it, their new values.
    cut: Vec<Route>,
    /// Its own tissue cells, ascending.
    cells: Vec<u32>,
    /// With the trees apart the wavefronts of the inflow trees' nodes, which each pass sweeps
    /// first; empty with the trees in the chain.
    trees: Fronts,
    /// The wavefronts of its own tissue cells and (with the trees in the chain) the nodes that
    /// feed the tissue, which each pass sweeps.
    fronts: Fronts,
    /// The wavefronts of the nodes that feed no tissue, which the step's end sweeps.
    venous_fronts: Fronts,
    /// The value of each cell at the step's start in mM: its own cells', the nodes' and the
    /// halo's.
    u: Vec<f64>,
    /// The value of each cell at the step's end, the bits of an `f64`: its own cells' and the
    /// nodes' as the passes sweep them, and the cut values received.
    next: Vec<AtomicU64>,
    /// The last pass each cell is due in ([`Revisit`]).
    stamps: Vec<AtomicU32>,
    /// The passes of the part so far, over the steps.
    pass: u32,
    /// Whether the next pass is the first of its step.
    first: bool,
    /// The sums `[q, q u']` of each ball segment of the other parts, as received.
    received: Vec<[f64; 2]>,
    /// With the trees apart the in-flows `[q, q u']` of each tissue cell from its nodes, its own
    /// cells' summed in the pass before the tissue ([`sweep::links_before`]); empty with the
    /// trees in the chain or without wells.
    links: Vec<[f64; 2]>,
    /// The sums of its segments of the balls whose nodes feed the tissue, sent in each pass.
    segments: Vec<u8>,
    /// The sums of its segments of the balls whose nodes feed no tissue, sent at the step's end.
    venous_segments: Vec<u8>,
    /// Whether a segment sum received in the pass differs from the one used.
    segments_changed: bool,
    /// Whether the step has begun and its halo is on its way: the routes are the halo's.
    begun: bool,
    /// The step's inflows.
    inflows: Inflows,
    /// The boundary faces it books: of its own tissue cells, and the roots on part 0.
    faces: Vec<u32>,
    /// The amount that entered through each of its boundary faces since time 0 in mM um^3.
    inflow: Vec<Neumaier>,
    /// The amount that left through each of its boundary faces since time 0 in mM um^3.
    outflow: Vec<Neumaier>,
    /// The bricks of the grid it books, those of its layers.
    bricks: Vec<u64>,
    /// The compensation's amount of each of its bricks, then on part 0 of each chunk of the
    /// nodes, since time 0 in mM um^3.
    continuity: Vec<Neumaier>,
}

impl CpuPart {
    /// The part `part` of the sweep that `shared` describes, every cell at the field's initial
    /// concentration.
    fn new(shared: &Arc<Shared>, spatial: &Spatial, part: usize) -> CpuPart {
        let plan = &*shared.plan;
        let partition = &shared.partition;
        let (tissue, nodes) = (plan.tissue_cells, plan.cells() - plan.tissue_cells);
        let own = |c: usize| shared.tissue_part[c] as usize == part;
        let cells: Vec<u32> = (0..tissue as u32).filter(|&c| own(c as usize)).collect();
        let (trees, fronts, venous_fronts) = if shared.apart {
            let order = TreesApart::of_members(plan, |c| shared.holds(part, c), spatial)
                .expect("the plan takes the trees apart, and so does each part");
            let of = |range| Fronts::of_range(order.order(), range);
            (
                of(order.inflow_fronts()),
                of(order.tissue_fronts()),
                of(order.draining_fronts()),
            )
        } else {
            let order =
                SweepOrder::of_part_in_plan(plan, &shared.tissue_part, &spatial.cells, part);
            let venous = |c: usize| c >= tissue && shared.venous[c - tissue];
            let fronts = Fronts::of(&order, |c| !venous(c));
            let venous_fronts = Fronts::of(&order, venous);
            (Fronts::default(), fronts, venous_fronts)
        };
        let links = match shared.apart && plan.wells.is_some() {
            true => vec![[0.0; 2]; tissue],
            false => Vec::new(),
        };

        let axis = partition.axis().index();
        let range = partition.part_range(part);
        let mut sides = Vec::new();
        if part > 0 {
            sides.push((part - 1, range.start, range.start - 1));
        }
        if part + 1 < partition.parts() {
            sides.push((part + 1, range.end - 1, range.end));
        }
        let (mut neighbours, mut halo, mut cut) = (Vec::new(), Vec::new(), Vec::new());
        for (n, mine, theirs) in sides {
            let (send, receive) = (
                layer_cells(plan, axis, mine),
                layer_cells(plan, axis, theirs),
            );
            let tp = &shared.tissue_part;
            cut.push(Route::new(
                flowing_into(plan, tp, &send, n),
                flowing_into(plan, tp, &receive, part),
            ));
            halo.push(Route::new(send, receive));
            neighbours.push(n);
        }

        let faces: Vec<u32> = (0..plan.boundary_faces.len() as u32)
            .filter(|&f| {
                let c = plan.boundary_faces[f as usize].cell as usize;
                if c < tissue { own(c) } else { part == 0 }
            })
            .collect();
        let [bx, by, _] = bricks(plan.dims);
        let range = partition.part_range(part);
        let brick_list: Vec<u64> = (0..brick_count(plan.dims) as u64)
            .filter(|&b| {
                let at = [
                    b % bx as u64,
                    b / bx as u64 % by as u64,
                    b / (bx * by) as u64,
                ];
                range.contains(&(at[axis] as usize * BRICK))
            })
            .collect();
        let node_chunks = if part == 0 { chunks(nodes) } else { 0 };
        let layout = &shared.layout;
        CpuPart {
            part,
            shared: Arc::clone(shared),
            neighbours,
            halo,
            cut,
            cells,
            trees,
            fronts,
            venous_fronts,
            u: vec![plan.initial; plan.cells()],
            next: (0..plan.cells()).map(|_| AtomicU64::new(0)).collect(),
            stamps: (0..plan.cells()).map(|_| AtomicU32::new(0)).collect(),
            pass: 0,
            first: false,
            received: vec![[0.0; 2]; layout.well.len()],
            links,
            segments: vec![0; SEGMENT_BYTES * layout.fed[part].len()],
            venous_segments: vec![0; SEGMENT_BYTES * layout.venous[part].len()],
            segments_changed: false,
            begun: false,
            inflows: Inflows::default(),
            inflow: vec![Neumaier::default(); faces.len()],
            outflow: vec![Neumaier::default(); faces.len()],
            faces,
            continuity: vec![Neumaier::default(); brick_list.len() + node_chunks],
            bricks: brick_list,
        }
    }

    /// The routes of the values crossing its cuts now: the halo's from the step's begin until it
    /// settles, the cut values' after.
    fn routes(&self) -> &[Route] {
        if self.begun { &self.halo } else { &self.cut }
    }

    /// The route of the neighbour `n` among `routes`.
    fn route_of(&self, n: usize) -> usize {
        (self.neighbours.iter().position(|&m| m == n))
            .unwrap_or_else(|| panic!("part {n} is no neighbour of part {}", self.part))
    }

    /// The new value of the cell `c`.
    fn new_value(&self, c: usize) -> f64 {
        f64::from_bits(self.next[c].load(Ordering::Relaxed))
    }

    /// Sweeps the cells of `fronts` that `visit` takes as due with the values received, on the
    /// pool.
    fn sweep_fronts(&self, fronts: &Fronts, visit: &impl Visit) {
        let segments = PartSegments {
            part: self.part,
            shared: &self.shared,
            received: &self.received,
            links: self.shared.apart.then_some(self.links.as_slice()),
        };
        let Inflows { h, start, end } = &self.inflows;
        self.shared.pool.install(|| {
            let plan = &self.shared.plan;
            sweep::sweep_fronts(
                plan,
                &self.u,
                &self.next,
                *h,
                start,
                end,
                &segments,
                visit,
                fronts.iter(),
            );
        });
    }

    /// Writes the sums of its own segments among `list` (its segments of one kind, [`Layout`])
    /// from the new values into `out`, of the wells `due` takes (the others keep theirs).
    fn own_segments(&self, list: &[u32], due: impl Fn(usize) -> bool, out: &mut [u8]) {
        let (shared, plan) = (&*self.shared, &*self.shared.plan);
        let layout = &shared.layout;
        let own = |v: u64| shared.part_of_voxel(v) == self.part;
        let ahead = |c: usize| self.new_value(c);
        let mut wells: Vec<u32> = list.iter().map(|&s| layout.well[s as usize]).collect();
        wells.dedup();
        for w in wells.into_iter().map(|w| w as usize).filter(|&w| due(w)) {
            sweep::in_flow_segments(
                plan,
                w,
                own,
                |x| x,
                ahead,
                |segment| {
                    if let Some(sums) = segment.sums {
                        let slot = layout.slot[layout.first[w] + segment.k] as usize;
                        let bytes = &mut out[SEGMENT_BYTES * slot..SEGMENT_BYTES * (slot + 1)];
                        bytes[..VALUE_BYTES].copy_from_slice(&sums[0].to_ne_bytes());
                        bytes[VALUE_BYTES..].copy_from_slice(&sums[1].to_ne_bytes());
                    }
                },
            );
        }
    }

    /// Takes in the sums of the other parts' segments of one kind (`of` gives each part's list)
    /// from every part's buffer in `all`; returns whether one differs in its bits from the one
    /// used.
    fn take_segments(&mut self, all: &Gathered, of: impl Fn(&Layout, usize) -> &[u32]) -> bool {
        let partition = &self.shared.partition;
        let (cards, blocks) = (partition.cards(), partition.blocks());
        let layout = &self.shared.layout;
        let wells = (self.shared.plan.wells.as_ref()).map_or(&[][..], |w| w.wells.wells());
        let mut changed = false;
        for rank in 0..cards {
            let bytes = all.of(rank);
            let mut at = 0;
            for p in rank * blocks..(rank + 1) * blocks {
                let list = of(layout, p);
                let len = SEGMENT_BYTES * list.len();
                if p != self.part {
                    let (theirs, _) = bytes[at..at + len].as_chunks::<SEGMENT_BYTES>();
                    for (&s, sums) in list.iter().zip(theirs) {
                        let new = read_sums(sums);
                        let used = &mut self.received[s as usize];
                        if new.map(f64::to_bits) != used.map(f64::to_bits) {
                            *used = new;
                            changed = true;
                            let well = &wells[layout.well[s as usize] as usize];
                            let node = self.shared.plan.tissue_cells + well.node as usize;
                            self.stamps[node].store(self.pass + 1, Ordering::Relaxed);
                        }
                    }
                }
                at += len;
            }
            debug_assert_eq!(at, bytes.len(), "the segment sums of rank {rank}");
        }
        changed
    }

    /// Books the step's boundary faces, its bricks' and on part 0 the nodes' chunks'
    /// compensation, then commits the new values of its cells and the nodes.
    fn book(&mut self) {
        let plan = &*self.shared.plan;
        let Inflows { h, start, end } = &self.inflows;
        let h = *h;
        let (u, next) = (&self.u, &self.next);
        let new = |c: usize| f64::from_bits(next[c].load(Ordering::Relaxed));
        (self.faces.par_iter())
            .zip(self.inflow.par_iter_mut())
            .zip(self.outflow.par_iter_mut())
            .for_each(|((&f, i), o)| {
                let face = &plan.boundary_faces[f as usize];
                sweep::book_face(face, u, new, h, start, end, i, o);
            });
        let (bricks, chunks) = self.continuity.split_at_mut(self.bricks.len());
        (bricks.par_iter_mut().zip(&self.bricks)).for_each(|(total, &b)| {
            total.merge(sweep::brick_continuity(plan, b, h, new));
        });
        (chunks.par_iter_mut().enumerate()).for_each(|(k, total)| {
            total.merge(sweep::chunk_continuity(plan, k, h, new));
        });
        let u = &mut self.u;
        for &c in &self.cells {
            u[c as usize] = new(c as usize);
        }
        for (c, u) in u.iter_mut().enumerate().skip(plan.tissue_cells) {
            *u = new(c);
        }
    }
}

impl PartSweep for CpuPart {
    fn part(&self) -> usize {
        self.part
    }

    fn field(&self) -> &str {
        self.shared.plan.field()
    }

    fn neighbours(&self) -> &[usize] {
        &self.neighbours
    }

    fn begin(&mut self, t: f64, h: f64) -> Result<(), VoxelError> {
        let boundaries = &self.shared.plan.boundaries;
        self.inflows = Inflows {
            h,
            start: boundaries.iter().map(|b| b.inflow.at(t)).collect(),
            end: boundaries.iter().map(|b| b.inflow.at(t + h)).collect(),
        };
        let u = &self.u;
        for route in &mut self.halo {
            route.pack(|c| u[c]);
        }
        self.begun = true;
        self.first = true;
        Ok(())
    }

    fn sweep(&mut self) -> Result<(), VoxelError> {
        self.pass += 1;
        let revisit = Revisit {
            all: std::mem::take(&mut self.first),
            pass: self.pass,
            part: self.part,
            shared: &self.shared,
            stamps: &self.stamps,
        };
        if self.shared.apart {
            // The inflow trees' nodes, then the pass before the tissue: each of its own tissue
            // cells that is due sums its in-flows from their new values.
            self.sweep_fronts(&self.trees, &revisit);
            if !self.links.is_empty() {
                let (shared, part) = (&*self.shared, self.part);
                let due = |c: usize| shared.holds(part, c) && revisit.due(c);
                let links = &mut self.links;
                let next = &self.next;
                shared
                    .pool
                    .install(|| sweep::links_before(&shared.plan, next, due, links));
            }
        }
        self.sweep_fronts(&self.fronts, &revisit);
        let next = &self.next;
        for route in &mut self.cut {
            route.pack(|c| f64::from_bits(next[c].load(Ordering::Relaxed)));
        }
        // A segment's sums change only with the new value of a voxel flowing into the node,
        // which stamps the node with the pass.
        let (shared, all) = (&*self.shared, revisit.all);
        let wells = (shared.plan.wells.as_ref()).map_or(&[][..], |w| w.wells.wells());
        let due = |w: usize| {
            let node = shared.plan.tissue_cells + wells[w].node as usize;
            all || self.stamps[node].load(Ordering::Relaxed) == self.pass
        };
        let mut segments = std::mem::take(&mut self.segments);
        self.own_segments(&shared.layout.fed[self.part], due, &mut segments);
        self.segments = segments;
        Ok(())
    }

    fn outgoing(&self, to: usize) -> &[u8] {
        &self.routes()[self.route_of(to)].outgoing
    }

    fn segments(&self) -> &[u8] {
        &self.segments
    }

    fn incoming(&mut self, from: usize) -> &mut [u8] {
        let r = self.route_of(from);
        let routes = if self.begun {
            &mut self.halo
        } else {
            &mut self.cut
        };
        &mut routes[r].incoming
    }

    fn set_segments(&mut self, all: &Gathered) {
        let changed = self.take_segments(all, |layout, p| &layout.fed[p]);
        self.segments_changed |= changed;
    }

    fn settle(&mut self) -> bool {
        if self.begun {
            self.begun = false;
            for route in &self.halo {
                for (c, value) in route.received() {
                    self.u[c] = value;
                    self.next[c].store(value.to_bits(), Ordering::Relaxed);
                }
            }
            return true;
        }
        let mut changed = std::mem::take(&mut self.segments_changed);
        let (shared, next) = (&*self.shared, self.pass + 1);
        for route in &self.cut {
            for (c, value) in route.received() {
                if self.next[c].swap(value.to_bits(), Ordering::Relaxed) != value.to_bits() {
                    changed = true;
                    for &d in shared.downwind.of_cell(c) {
                        if shared.holds(self.part, d as usize) {
                            self.stamps[d as usize].store(next, Ordering::Relaxed);
                        }
                    }
                }
            }
        }
        changed
    }

    fn venous_segments(&mut self) -> Result<&[u8], VoxelError> {
        let mut segments = std::mem::take(&mut self.venous_segments);
        self.own_segments(
            &self.shared.layout.venous[self.part],
            |_| true,
            &mut segments,
        );
        self.venous_segments = segments;
        Ok(&self.venous_segments)
    }

    fn set_venous_segments(&mut self, all: &Gathered) -> Result<(), VoxelError> {
        self.take_segments(all, |layout, p| &layout.venous[p]);
        Ok(())
    }

    fn finish(&mut self) -> Result<(), VoxelError> {
        self.sweep_fronts(&self.venous_fronts, &Every);
        let pool = Arc::clone(&self.shared.pool);
        pool.install(|| self.book());
        Ok(())
    }
}

/// The tally of the passes of the steps so far.
#[derive(Debug, Default, Clone, Copy)]
struct Tally {
    /// The steps.
    steps: u64,
    /// The fewest passes of a step.
    min: u32,
    /// The most passes of a step.
    max: u32,
    /// The passes of all the steps.
    sum: u64,
}

/// A rank of [`Parts`]: its blocks and the buffers of its exchanges.
struct Rank {
    /// The parts of the rank, its blocks in their order.
    blocks: Vec<CpuPart>,
    /// The buffers its steps reuse.
    buffers: Buffers,
}

/// The CPU's sweep cut into the parts of a partition, one rank per card, and the values gathered
/// from them after each step.
pub(crate) struct Parts {
    /// What the parts share.
    shared: Arc<Shared>,
    /// The exchange between the ranks.
    exchange: Arc<HostExchange>,
    /// Each rank: its blocks in their order and its buffers.
    ranks: Vec<Mutex<Rank>>,
    /// The value of each cell in mM, gathered from the parts after each step; set from outside, it
    /// reaches the parts before the next step.
    pub(crate) u: Vec<f64>,
    /// Whether `u` was set from outside since the last gather.
    dirty: bool,
    /// The boundary faces in the order of their keys ([`TransportPlan::boundary_order`]).
    face_order: Vec<u32>,
    /// The passes of the steps so far.
    tally: Tally,
}

impl std::fmt::Debug for Parts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Parts")
            .field("partition", &self.shared.partition)
            .field("cells", &self.u.len())
            .field("tally", &self.tally)
            .finish_non_exhaustive()
    }
}

/// The lock of `m`; a lock poisoned by a rank that panicked still holds its parts.
fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Parts {
    /// The sweep of `plan` cut by `partition` on the threads of `pool`, every cell at the field's
    /// initial concentration; built on the threads of the rayon pool it is called in. With the
    /// partition's trees apart ([`Partition::trees_apart`]) the parts sweep them apart where the
    /// plan does ([`TransportPlan::trees_apart`]), else in the chain.
    pub(crate) fn new(
        plan: &Arc<TransportPlan>,
        partition: &Partition,
        pool: &Arc<ThreadPool>,
    ) -> Parts {
        let [nx, ny, _] = plan.dims;
        let axis = partition.axis().index();
        let mut shared = Shared {
            plan: Arc::clone(plan),
            pool: Arc::clone(pool),
            partition: partition.clone(),
            layer_parts: partition.layer_parts(),
            stride: [1, nx, nx * ny][axis] as u64,
            tissue_part: tissue_parts(plan, partition),
            venous: venous_nodes(plan),
            layout: Layout::default(),
            downwind: Downwind::of(plan),
            apart: partition.has_trees_apart() && plan.trees_apart().is_some(),
        };
        shared.layout = Layout::of(&shared);
        let shared = Arc::new(shared);
        // The order of a wavefront's cells, the same for every part: sorted once.
        let spatial = Spatial::of(plan).expect("the plan's own order took its keys");
        let blocks = partition.blocks();
        let ranks = (0..partition.cards())
            .map(|card| {
                let blocks = (card * blocks..(card + 1) * blocks)
                    .map(|p| CpuPart::new(&shared, &spatial, p))
                    .collect();
                Mutex::new(Rank {
                    blocks,
                    buffers: Buffers::default(),
                })
            })
            .collect();
        Parts {
            exchange: HostExchange::new(partition.cards()),
            ranks,
            u: vec![plan.initial; plan.cells()],
            dirty: false,
            face_order: plan.boundary_order(),
            tally: Tally::default(),
            shared,
        }
    }

    /// Whether the parts sweep the trees apart from the tissue ([`TreesApart`]).
    pub(crate) fn is_apart(&self) -> bool {
        self.shared.apart
    }

    /// The values to set from outside: they reach the parts before the next step.
    pub(crate) fn values_mut(&mut self) -> &mut [f64] {
        self.dirty = true;
        &mut self.u
    }

    /// One step of `h` s from `t` on every rank, then the values gathered.
    ///
    /// Errors: those of [`step_on_rank`].
    pub(crate) fn step(&mut self, t: f64, h: f64) -> Result<(), VoxelError> {
        if self.dirty {
            self.scatter();
        }
        let exchange: Arc<dyn Exchange> = self.exchange.clone();
        let ranks = &self.ranks;
        let passes = on_ranks(Arc::clone(&exchange), |rank| {
            let Rank { blocks, buffers } = &mut *locked(&ranks[rank]);
            step_on_rank(rank, &*exchange, blocks, buffers, t, h)
        })?;
        debug_assert!(passes.windows(2).all(|w| w[0] == w[1]), "{passes:?}");
        let passes = passes[0];
        let tally = &mut self.tally;
        (tally.min, tally.max) = if tally.steps == 0 {
            (passes, passes)
        } else {
            (tally.min.min(passes), tally.max.max(passes))
        };
        tally.steps += 1;
        tally.sum += u64::from(passes);
        self.gather();
        Ok(())
    }

    /// The passes of the steps so far; 0 each before the first.
    pub(crate) fn passes(&self) -> PassStats {
        let Tally {
            steps,
            min,
            max,
            sum,
        } = self.tally;
        let mean = if steps == 0 {
            0.0
        } else {
            sum as f64 / steps as f64
        };
        PassStats { min, mean, max }
    }

    /// Calls `f` with each part.
    fn each_part(&self, mut f: impl FnMut(&CpuPart)) {
        for rank in &self.ranks {
            locked(rank).blocks.iter().for_each(&mut f);
        }
    }

    /// The parts' values into `u`: each tissue cell's from its part, the nodes' from part 0.
    fn gather(&mut self) {
        let tissue = self.shared.plan.tissue_cells;
        let mut u = std::mem::take(&mut self.u);
        self.each_part(|part| {
            for &c in &part.cells {
                u[c as usize] = part.u[c as usize];
            }
            if part.part == 0 {
                u[tissue..].copy_from_slice(&part.u[tissue..]);
            }
        });
        self.u = u;
    }

    /// `u` into the parts: each its own tissue cells' and every node's.
    fn scatter(&mut self) {
        let tissue = self.shared.plan.tissue_cells;
        for rank in &self.ranks {
            for part in locked(rank).blocks.iter_mut() {
                for &c in &part.cells {
                    part.u[c as usize] = self.u[c as usize];
                }
                part.u[tissue..].copy_from_slice(&self.u[tissue..]);
            }
        }
        self.dirty = false;
    }

    /// The amounts that entered and left through each boundary since time 0, each face's sums
    /// gathered from its part ([`sweep::boundary_totals`]).
    pub(crate) fn totals(&self) -> (Vec<f64>, Vec<f64>) {
        let plan = &*self.shared.plan;
        let n = plan.boundary_faces.len();
        let (mut inflow, mut outflow) =
            (vec![Neumaier::default(); n], vec![Neumaier::default(); n]);
        self.each_part(|part| {
            for ((&f, i), o) in part.faces.iter().zip(&part.inflow).zip(&part.outflow) {
                (inflow[f as usize], outflow[f as usize]) = (*i, *o);
            }
        });
        sweep::totals(plan, &self.face_order, &inflow, &outflow)
    }

    /// The compensation's amount of each brick of the grid, then of each chunk of the nodes,
    /// since time 0, gathered from their parts.
    pub(crate) fn continuity_parts(&self) -> Vec<Neumaier> {
        let plan = &*self.shared.plan;
        let bricks = brick_count(plan.dims);
        let nodes = plan.cells() - plan.tissue_cells;
        let mut all = vec![Neumaier::default(); bricks + chunks(nodes)];
        self.each_part(|part| {
            let (own, node_chunks) = part.continuity.split_at(part.bricks.len());
            for (&b, &total) in part.bricks.iter().zip(own) {
                all[b as usize] = total;
            }
            if part.part == 0 {
                all[bricks..].copy_from_slice(node_chunks);
            }
        });
        all
    }
}
