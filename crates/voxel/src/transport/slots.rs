//! The cells of the implicit sweep in the slots of a device ([`Slots`]), and the arrays of each
//! slot a device's sweep ([`super::gpu`]) reads, built on the host from the plan.
//!
//! The slots hold the cells in the plan's order ([`super::SweepOrder::cells`]): by wavefront, each
//! wavefront's cells ascending, so a wavefront is one range of slots and the cells upwind of it
//! lie in the ranges just before it. The empty voxels have no slot. Each slot's arrays are side
//! by side, one array per value (and per face): a wavefront reads its own values as runs of
//! the memory and its neighbours' from the slots it has just written, which the device's cache
//! still holds. Measured on set 10 beads at 100 um on an RTX 4090 (Task 5b), a step of the
//! wavefronts took 280 ms with the cells in their voxels, 117 ms with the voxels in bricks of 4
//! by 4 by 4 and 80 ms with the cells in this order.
//!
//! A tissue cell finds its neighbours by their slots, six per cell in the order of its row
//! (the faces towards -z, -y, -x, +x, +y, +z): the slot of a tissue cell across a tissue face,
//! [`BEAD`] with the boundary face of a bead link, or [`NONE`]. The flow and the diffusive
//! conductance of a tissue face are kept once, at the slot of its lower cell (the face towards
//! `+axis`), the flow signed from the lower cell to the upper; a cell reads its faces towards
//! `-axis` at its neighbours'. A bead link's flow and conductance are its boundary face's.

use rayon::prelude::*;

use super::plan::{FaceKind, NONE, TransportPlan};
use crate::cuda::Real;

/// The bit of a slot's word ([`Slots::words`]) that marks a node: its index in the other bits.
pub(crate) const NODE: u32 = 1 << 31;

/// The bit of a node's word that marks a node some ball's links flow into, which the tasks of
/// its wavefront sum ([`Wavefronts`]).
pub(crate) const BALL: u32 = 1 << 30;

/// The bit of a neighbour ([`Slots::neighbours`]) that marks a bead link: the index of its
/// boundary face in the other bits ([`NONE`] is no neighbour).
pub(crate) const BEAD: u32 = 1 << 31;

/// The faces of a cell's row in its order: towards -z, -y, -x, +x, +y, +z.
pub(crate) const FACES: usize = 6;

/// The index among a cell's [`FACES`] of its face along `axis` (0, 1, 2 for x, y, z) towards
/// `+axis` where `upper`, towards `-axis` where not.
fn face_index(axis: usize, upper: bool) -> usize {
    if upper { 3 + axis } else { 2 - axis }
}

/// The axis (0, 1 or 2 for x, y or z) of a tissue face of `kind`.
fn axis_of(kind: FaceKind) -> usize {
    match kind {
        FaceKind::TissueX => 0,
        FaceKind::TissueY => 1,
        FaceKind::TissueZ => 2,
        kind => unreachable!("a tissue face of the kind {kind:?}"),
    }
}

/// The axis (0, 1 or 2 for x, y or z) along which the voxels `a` and `b` of a grid of `dims`
/// voxels are neighbours.
fn axis_between(a: usize, b: usize, dims: [usize; 3]) -> usize {
    let [nx, ny, _] = dims;
    let ijk = |v: usize| [v % nx, v / nx % ny, v / (nx * ny)];
    let (a, b) = (ijk(a), ijk(b));
    (0..3).find(|&d| a[d] != b[d]).expect("two voxels apart")
}

/// The slots of the cells of a plan: the inverse of its order.
pub(crate) struct Slots<'a> {
    /// The plan.
    plan: &'a TransportPlan,
    /// The slot of each cell.
    slot: Vec<u32>,
    /// The voxel of each tissue cell.
    voxel_of: Vec<u32>,
}

impl<'a> Slots<'a> {
    /// The slots of the cells of `plan`, which has fewer cells than a 32-bit index holds.
    pub(crate) fn new(plan: &'a TransportPlan) -> Slots<'a> {
        let cells = plan.order.cells();
        assert_eq!(cells.len(), plan.cells(), "the order holds every cell once");
        let mut slot = vec![NONE; cells.len()];
        for (s, &c) in cells.iter().enumerate() {
            let at = slot.get_mut(c as usize);
            assert!(
                at.as_ref().is_some_and(|at| **at == NONE),
                "the order holds every cell once: the cell {c} at {s}"
            );
            *at.unwrap() = s as u32;
        }
        let mut voxel_of = vec![0u32; plan.tissue_cells];
        for (v, &c) in plan.voxel_cell.iter().enumerate() {
            if c != NONE {
                voxel_of[c as usize] = v as u32;
            }
        }
        Slots {
            plan,
            slot,
            voxel_of,
        }
    }

    /// The slot of the cell `c`.
    pub(crate) fn slot(&self, c: u32) -> u32 {
        self.slot[c as usize]
    }

    /// The slot of each cell, the slots given up.
    pub(crate) fn into_slots(self) -> Vec<u32> {
        self.slot
    }

    /// The cell in each slot.
    pub(crate) fn cells(&self) -> &[u32] {
        self.plan.order.cells()
    }

    /// The voxel of each tissue cell.
    pub(crate) fn voxels(&self) -> &[u32] {
        &self.voxel_of
    }

    /// The values `per_cell` of the cells in their slots.
    pub(crate) fn values<T: Copy + Send + Sync>(&self, per_cell: &[T]) -> Vec<T> {
        (self.cells().par_iter())
            .map(|&c| per_cell[c as usize])
            .collect()
    }

    /// The word of each slot: a tissue cell's tissue fraction (an `f32` above 0, its bits), a
    /// node's index with [`NODE`], and [`BALL`] where `balls` marks it (per node).
    pub(crate) fn words(&self, balls: &[bool]) -> Vec<u32> {
        let (plan, tissue_cells) = (self.plan, self.plan.tissue_cells);
        (self.cells().par_iter())
            .map(|&c| {
                let c = c as usize;
                if c < tissue_cells {
                    let t = plan.tissue[self.voxel_of[c] as usize];
                    debug_assert!(t > 0.0, "a tissue cell's fraction {t} is above 0");
                    t.to_bits()
                } else {
                    let n = c - tissue_cells;
                    NODE | n as u32 | if balls[n] { BALL } else { 0 }
                }
            })
            .collect()
    }

    /// The [`FACES`] neighbours of each slot, a face after the other, each face's of every slot
    /// side by side: a tissue cell's across each tissue face, [`BEAD`] with the boundary face of
    /// a bead link (a bead voxel beside the cell), [`NONE`] where there is neither (and for every
    /// face of a node).
    pub(crate) fn neighbours(&self) -> Vec<u32> {
        let (plan, n) = (self.plan, self.slot.len());
        let n_faces = plan.faces.len();
        let mut nb = vec![NONE; FACES * n];
        let mut planes = nb.chunks_mut(n.max(1));
        let mut plane = || planes.next().unwrap_or_default();
        let (p0, p1, p2, p3, p4, p5) = (plane(), plane(), plane(), plane(), plane(), plane());
        let cells = self.cells();
        (cells.par_iter(), p0, p1, p2, p3, p4, p5)
            .into_par_iter()
            .for_each(|(&c, n0, n1, n2, n3, n4, n5)| {
                let c = c as usize;
                if c >= plan.tissue_cells {
                    return;
                }
                let mut row = [NONE; FACES];
                let (faces, bounds) = plan.row(c);
                for &f in faces {
                    let face = &plan.faces[f as usize];
                    let (up, down) = (face.up as usize, face.down as usize);
                    let other = if up == c { down } else { up };
                    // The tissue cells are numbered in the order of their voxels.
                    row[face_index(axis_of(face.kind), other > c)] = self.slot[other];
                }
                for &f in bounds {
                    let b = f as usize - n_faces;
                    let face = &plan.boundary_faces[b];
                    if face.outside == NONE {
                        continue;
                    }
                    let (v, bead) = (self.voxel_of[c] as usize, face.outside as usize);
                    let axis = axis_between(v, bead, plan.dims);
                    // A bead link is a face no tissue face is: of no other value.
                    debug_assert!(b < (BEAD - 1) as usize, "boundary face {b} below the bit");
                    row[face_index(axis, bead > v)] = BEAD | b as u32;
                }
                [*n0, *n1, *n2, *n3, *n4, *n5] = row;
            });
        nb
    }

    /// The signed flows and the diffusive conductances of each slot's tissue faces towards
    /// `+x`, `+y` and `+z` in `R` (an axis after the other, each axis's of every slot side by
    /// side): the flow from the slot's cell to its neighbour, 0 where there is no such face.
    pub(crate) fn faces<R: Real>(&self) -> (Vec<R>, Vec<R>) {
        let (plan, n) = (self.plan, self.slot.len());
        let zero = R::from_f64(0.0);
        let (mut flow, mut diffusive) = (vec![zero; 3 * n], vec![zero; 3 * n]);
        let mut flows = flow.chunks_mut(n.max(1));
        let mut conductances = diffusive.chunks_mut(n.max(1));
        let mut q = || flows.next().unwrap_or_default();
        let mut d = || conductances.next().unwrap_or_default();
        let (q0, q1, q2, d0, d1, d2) = (q(), q(), q(), d(), d(), d());
        let cells = self.cells();
        (cells.par_iter(), q0, q1, q2, d0, d1, d2)
            .into_par_iter()
            .for_each(|(&c, q0, q1, q2, d0, d1, d2)| {
                let c = c as usize;
                if c >= plan.tissue_cells {
                    return;
                }
                let (mut q, mut d) = ([zero; 3], [zero; 3]);
                for &f in plan.row(c).0 {
                    let face = &plan.faces[f as usize];
                    let (up, down) = (face.up as usize, face.down as usize);
                    let other = if up == c { down } else { up };
                    if other < c {
                        continue;
                    }
                    let axis = axis_of(face.kind);
                    q[axis] = R::from_f64(if up == c { face.flow } else { -face.flow });
                    d[axis] = R::from_f64(face.diffusive);
                }
                [*q0, *q1, *q2] = q;
                [*d0, *d1, *d2] = d;
            });
        (flow, diffusive)
    }

    /// The in-flows of each node (the edges whose flow runs into it, then its roots whose flow
    /// does, each in the order of its row) of the `entries` the device holds: where each node's
    /// start (and the end of the last), where its roots start, and each in-flow's upwind slot or
    /// boundary and flow, padded to `entries` values.
    pub(crate) fn node_inflows<R: Real>(
        &self,
        entries: usize,
    ) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<R>) {
        let plan = self.plan;
        let nodes = plan.cells() - plan.tissue_cells;
        let n_faces = plan.faces.len();
        let (mut start, mut split) = (Vec::with_capacity(nodes + 1), Vec::with_capacity(nodes));
        let (mut from, mut flow) = (Vec::with_capacity(entries), Vec::with_capacity(entries));
        start.push(0u32);
        for n in 0..nodes {
            let c = plan.tissue_cells + n;
            let (faces, bounds) = plan.row(c);
            for &f in faces {
                let face = &plan.faces[f as usize];
                assert_eq!(face.kind, FaceKind::Edge, "a node's face is an edge");
                if face.down as usize == c && face.flow > 0.0 {
                    from.push(self.slot(face.up));
                    flow.push(R::from_f64(face.flow));
                }
            }
            split.push(from.len() as u32);
            for &f in bounds {
                let face = &plan.boundary_faces[f as usize - n_faces];
                assert_eq!(face.diffusive, 0.0, "a root does not diffuse");
                if face.flow > 0.0 {
                    from.push(face.boundary);
                    flow.push(R::from_f64(face.flow));
                }
            }
            start.push(from.len() as u32);
        }
        assert!(from.len() <= entries, "the nodes' in-flows counted");
        from.resize(entries.max(1), 0);
        flow.resize(entries.max(1), R::from_f64(0.0));
        (start, split, from, flow)
    }

    /// The slot of each node.
    pub(crate) fn node_slots(&self) -> Vec<u32> {
        let tissue_cells = self.plan.tissue_cells;
        self.slot[tissue_cells..].to_vec()
    }

    /// The wavefronts of the slots and the tasks of the nodes `balls` marks (per node), each
    /// node's wells' boxes in its wells' order, 32 rows a task.
    pub(crate) fn wavefronts(&self, balls: &[bool]) -> Wavefronts {
        let plan = self.plan;
        let order = &plan.order;
        let tissue_cells = plan.tissue_cells;
        let mut fronts = Vec::with_capacity(order.depth());
        let mut tasks: Vec<BallTaskArg> = Vec::new();
        let (mut start, mut ball) = (0u32, 0u32);
        for d in 0..order.depth() {
            let cells = order.wavefront(d);
            let task_first = tasks.len() as u32;
            for (i, &c) in cells.iter().enumerate() {
                let c = c as usize;
                if c < tissue_cells || !balls[c - tissue_cells] {
                    continue;
                }
                let wells = plan
                    .wells
                    .as_ref()
                    .expect("a node whose balls flow in has wells");
                let first = tasks.len() as u32;
                for &well in wells.wells_of_node(c - tissue_cells) {
                    let chunks = wells.box_rows(well as usize).div_ceil(32) as u32;
                    tasks.extend((0..chunks).map(|chunk| BallTaskArg {
                        slot: start + i as u32,
                        well,
                        chunk,
                        first,
                        count: 0,
                        ball,
                    }));
                }
                let count = tasks.len() as u32 - first;
                (tasks[first as usize..].iter_mut()).for_each(|t| t.count = count);
                ball += 1;
            }
            fronts.push(Wavefront {
                start,
                cells: cells.len() as u32,
                task_first,
                tasks: tasks.len() as u32 - task_first,
            });
            start += cells.len() as u32;
        }
        Wavefronts { fronts, tasks }
    }
}

/// A wavefront of the slots: its cells a thread each (a node some ball flows into returns at
/// once), and the tasks of those nodes a warp each.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Wavefront {
    /// Its first slot.
    pub(crate) start: u32,
    /// Its cells.
    pub(crate) cells: u32,
    /// Its first task.
    pub(crate) task_first: u32,
    /// Its tasks.
    pub(crate) tasks: u32,
}

/// A task of a wavefront as the kernels read it, `sweep.cu`'s `BallTask`: 32 rows of the box of
/// a well of a node whose balls flow into it, summed by a warp.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct BallTaskArg {
    /// The node's slot.
    pub(crate) slot: u32,
    /// The well.
    pub(crate) well: u32,
    /// The rows' first over 32.
    pub(crate) chunk: u32,
    /// The node's first task, where its tasks' sums start.
    pub(crate) first: u32,
    /// The node's tasks.
    pub(crate) count: u32,
    /// The node's counter of its tasks finished.
    pub(crate) ball: u32,
}

const _: () = assert!(std::mem::size_of::<BallTaskArg>() == 24);

// SAFETY: plain old data of the kernels' `BallTask`.
unsafe impl cudarc::driver::DeviceRepr for BallTaskArg {}
// SAFETY: zero bits are a valid task.
unsafe impl cudarc::driver::ValidAsZeroBits for BallTaskArg {}

/// The wavefronts of a sweep and the tasks of their nodes some ball flows into.
pub(crate) struct Wavefronts {
    /// The wavefronts.
    pub(crate) fronts: Vec<Wavefront>,
    /// The tasks, a wavefront's after the one's before.
    pub(crate) tasks: Vec<BallTaskArg>,
}
