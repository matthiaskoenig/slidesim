//! The flows of the transport on the device read back in the order of the cells
//! ([`DeviceFlows::view`]), to compare with the host's plan.

use super::{
    BALL, DeviceFlows, FACES, FlowLinks, Flows, FlowsIn, NODE, SLOT_BEADS, StoredLinks, download,
    slot_tissue,
};
use crate::VoxelError;
use crate::cuda::Real;
use crate::cuda::memory::BEAD_GROUP;
use crate::reduce;
use crate::transport::plan::NONE;

/// Where a flow into a cell comes from ([`FlowsView::in_flows`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Upwind {
    /// The cell of this index: the tissue cells in the order of their voxels, then the nodes.
    Cell(u32),
    /// The boundary of this index ([`crate::transport::TransportPlan::boundaries`]).
    Boundary(u32),
}

/// The flows of the transport on the device read back in the order of the cells, to compare
/// with the host's plan ([`DeviceFlows::view`]).
#[derive(Debug, Clone, PartialEq)]
pub struct FlowsView {
    /// The cells by wavefront, the order of the sweep: the slots' cells.
    pub cells: Vec<u32>,
    /// Where each wavefront starts in `cells`, and the end of the last.
    pub offsets: Vec<usize>,
    /// The flows into each cell above 0 in um^3/s (each as the device holds it), in the order
    /// of the cell's row: a tissue cell's tissue faces towards -z, -y, -x, +x, +y, +z, its well
    /// links, its bead links; a node's edges, its wells' links, its roots.
    pub in_flows: Vec<Vec<(Upwind, f64)>>,
    /// The continuity residual of each cell as the device holds it.
    pub continuity: Vec<f64>,
    /// The number of the links into each node whose balls flow into it, per segment of its
    /// wells' boxes' rows ([`crate::wells::segments`]): its wells in their order, each box's
    /// segments row after row, each row's left to right; none for another cell
    /// ([`crate::transport::TransportPlan::ball_segment_links`]).
    pub segment_links: Vec<Vec<u32>>,
    /// The volume source of each tissue cell from the voxels' bits the device holds, in `REAL`
    /// as the build and the sweep find it, in the order of the tissue cells; empty where the
    /// flows have none ([`crate::transport::TransportPlan::source`]).
    pub source: Vec<f64>,
    /// In single precision the sum of each node's in-flows as the device holds it, the sweep's
    /// `q_in` of the node, in the order of the nodes; empty in double
    /// ([`crate::transport::TransportPlan::node_in_flows_single`]).
    pub node_in_flows: Vec<f32>,
    /// In single precision with the well links stored (or walked, as a build that stores them
    /// stores them) the flows of each cell's links out of it into the balls' nodes in um^3/s as
    /// the cell holds them, with which it takes their amounts itself, in the order of the wells;
    /// empty in double and without wells.
    pub out_flows: Vec<Vec<f64>>,
}

impl DeviceFlows {
    /// The flows read back in the order of the cells ([`FlowsView`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy fails.
    pub fn view(&self) -> Result<FlowsView, VoxelError> {
        match &self.inner {
            FlowsIn::Single(f) => f.view(),
            FlowsIn::Double(f) => f.view(),
        }
    }

    /// The boundary faces in the order the totals sum them in and the bead links' keys, as the
    /// build read them back ([`Flows::bound_order`], [`Flows::bound_keys`]).
    pub(crate) fn boundary_order(&self) -> (&[u32], &[u64]) {
        match &self.inner {
            FlowsIn::Single(f) => (&f.bound_order, &f.bound_keys),
            FlowsIn::Double(f) => (&f.bound_order, &f.bound_keys),
        }
    }
}

/// The directions of the bead links of the voxel `v` of the records `records` (bit k for the
/// direction k) and its first bead link: `kernels/beads.cuh`'s `bead_links_of` on the host.
fn bead_links_of(records: &[u32], v: usize) -> (u32, u32) {
    let group = BEAD_GROUP as usize;
    let (g, r) = (v / group, v % group);
    let record = &records[8 * g..8 * g + 8];
    let bytes = |i: usize| (record[1 + i / 4] >> (8 * (i % 4))) & 0xff;
    let before: u32 = (0..r).map(|i| bytes(i).count_ones()).sum();
    (bytes(r) & 0x3f, record[0] + before)
}

/// The neighbour of the voxel `v` of a grid of `dims` voxels across the face `k` of its row
/// (towards -z, -y, -x, +x, +y, +z), where the grid has one.
fn neighbour(dims: [usize; 3], v: usize, k: usize) -> Option<usize> {
    let ijk = crate::grid::ijk(dims, v);
    let axis = if k < 3 { 2 - k } else { k - 3 };
    let stride = [1, dims[0], dims[0] * dims[1]][axis];
    if k < 3 {
        (ijk[axis] > 0).then(|| v - stride)
    } else {
        (ijk[axis] + 1 < dims[axis]).then(|| v + stride)
    }
}

impl<R: Real> Flows<R> {
    /// The cell of each slot: the tissue cells in the order of their voxels, then the nodes.
    fn slot_cells(&self) -> Vec<u32> {
        let mut cells = vec![0u32; self.cells];
        let mut c = 0u32;
        for &s in &self.voxel_slot {
            if s != NONE {
                cells[s as usize] = c;
                c += 1;
            }
        }
        for &s in &self.node_slot {
            cells[s as usize] = c;
            c += 1;
        }
        cells
    }

    /// The flows read back in the order of the cells ([`DeviceFlows::view`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy fails.
    fn view(&self) -> Result<FlowsView, VoxelError> {
        let d = &self.device;
        let what = "the flows from the device";
        let c = self.cells;
        let word = download(d, &self.word, 0..c, what)?;
        let voxel = download(d, &self.voxel, 0..c, what)?;
        let records = match &self.bead_links {
            Some(records) => download(d, records, 0..records.slice.len(), what)?,
            None => Vec::new(),
        };
        let flow = download(d, &self.flow, 0..3 * c, what)?;
        let residual = download(d, &self.residual, 0..c, what)?;
        let source_bits = match &self.source {
            Some(q) => {
                let bits = download(d, &q.voxels, 0..q.voxels.slice.len(), what)?;
                Some((bits, q.rate_per_s, q.volume))
            }
            None => None,
        };
        let bn = self.bound_of_host.len();
        let bound_flow = download(d, &self.bound_flow, 0..bn, what)?;
        let n = self.nodes;
        let node_start = download(d, &self.node_start, 0..n + 1, what)?;
        let node_split = download(d, &self.node_split, 0..n, what)?;
        let entries = node_start.last().copied().unwrap_or(0) as usize;
        let node_from = download(d, &self.node_from, 0..entries, what)?;
        let node_flow = download(d, &self.node_flow, 0..entries, what)?;
        let slot_cell = self.slot_cells();
        let mut out_flows = Vec::new();
        let links = match &self.wells {
            Some(w) => {
                let walked;
                let stored: &StoredLinks<R> = match &w.links {
                    FlowLinks::Stored(stored) => stored,
                    FlowLinks::Walked(links) => {
                        walked = self.walked_as_stored(links, w.count)?;
                        &walked
                    }
                };
                let segments = stored.segment_start.slice.len();
                let segment_start = download(d, &stored.segment_start, 0..segments, what)?;
                let total = *segment_start.last().unwrap_or(&0) as usize;
                if let Some(out) = &stored.out {
                    let n = out.count;
                    let cells = download(d, &out.cells, 0..n, what)?;
                    let start = download(d, &out.start, 0..n + 1, what)?;
                    let flows = download(d, &out.flow, 0..start[n] as usize, what)?;
                    out_flows = vec![Vec::new(); c];
                    for (i, &s) in cells.iter().enumerate() {
                        out_flows[slot_cell[s as usize] as usize] = (flows
                            [start[i] as usize..start[i + 1] as usize])
                            .iter()
                            .map(|q| q.to_f64())
                            .collect();
                    }
                }
                Some((
                    download(d, &stored.csr.start, 0..c + 1, what)?,
                    download(d, &stored.csr.index, 0..total, what)?,
                    download(d, &stored.flow, 0..total, what)?,
                    segment_start,
                    download(d, &w.rows, 0..w.count, what)?,
                    download(d, &w.node_start, 0..n + 1, what)?,
                    download(d, &w.node_wells, 0..w.count, what)?,
                ))
            }
            None => None,
        };
        // The residuals ([`Flows::residual`]): in double in the order of the bricks, each brick's
        // tissue cells by their position in it, then the nodes; in single by slot.
        let mut continuity = vec![0.0; c];
        let dims = self.sizes.dims;
        if R::PRECISION == contracts::Precision::Single {
            for (s, r) in residual.iter().enumerate() {
                continuity[slot_cell[s] as usize] = r.to_f64();
            }
        } else {
            let bricks = reduce::brick_count(dims) as u64;
            let tissue = (0..bricks).flat_map(|b| reduce::brick_voxels(dims, b));
            let slots = (tissue.map(|v| self.voxel_slot[v as usize])).filter(|&s| s != NONE);
            for (at, s) in slots.chain(self.node_slot.iter().copied()).enumerate() {
                continuity[slot_cell[s as usize] as usize] = residual[at].to_f64();
            }
        }
        let tissue_cells = c - self.nodes;
        let mut source = vec![
            0.0;
            if source_bits.is_some() {
                tissue_cells
            } else {
                0
            }
        ];
        let mut in_flows = vec![Vec::new(); c];
        let mut segment_links = vec![Vec::new(); c];
        for s in 0..c {
            let cell = slot_cell[s] as usize;
            let w = word[s];
            let into = &mut in_flows[cell];
            if w & NODE == 0 {
                let v = voxel[s] as usize;
                if let (Some(q), Some((bits, rate, volume))) = (source.get_mut(cell), &source_bits)
                {
                    // `common.cuh`'s `volume_source`.
                    let on = bits[v / 64] >> (v % 64) & 1 == 1;
                    let t = f64::from(slot_tissue(w));
                    *q = R::from_f64(if on { rate * t * volume } else { 0.0 }).to_f64();
                }
                for k in 0..FACES {
                    let other = neighbour(dims, v, k).map_or(NONE, |w| self.voxel_slot[w]);
                    if other == NONE {
                        continue;
                    }
                    let axis = if k < 3 { 2 - k } else { k - 3 };
                    let q = if k < 3 {
                        flow[axis * c + other as usize].to_f64()
                    } else {
                        -flow[axis * c + s].to_f64()
                    };
                    if q > 0.0 {
                        into.push((Upwind::Cell(slot_cell[other as usize]), q));
                    }
                }
                if let Some((start, index, q, ..)) = &links {
                    for e in start[s] as usize..start[s + 1] as usize {
                        into.push((Upwind::Cell(slot_cell[index[e] as usize]), q[e].to_f64()));
                    }
                }
                // The bead links of a cell whose word has the bit, as the sweep finds them.
                let (mask, first) = if w & SLOT_BEADS == 0 || records.is_empty() {
                    (0, 0)
                } else {
                    bead_links_of(&records, v)
                };
                for k in 0..FACES {
                    if mask >> k & 1 == 0 {
                        continue;
                    }
                    let f = (first + (mask & ((1 << k) - 1)).count_ones()) as usize;
                    let q = bound_flow[f].to_f64();
                    if q > 0.0 {
                        into.push((Upwind::Boundary(self.bound_of_host[f]), q));
                    }
                }
            } else {
                let node = (w & !(NODE | BALL)) as usize;
                for e in node_start[node] as usize..node_split[node] as usize {
                    let from = Upwind::Cell(slot_cell[node_from[e] as usize]);
                    into.push((from, node_flow[e].to_f64()));
                }
                if let (
                    true,
                    Some((_, index, q, segment_start, rows, node_well_start, node_wells)),
                ) = (w & BALL != 0, &links)
                {
                    for &well in &node_wells
                        [node_well_start[node] as usize..node_well_start[node + 1] as usize]
                    {
                        let r = rows[well as usize];
                        let first = r.first as usize;
                        let end = first + r.count as usize * r.segments as usize;
                        for e in segment_start[first] as usize..segment_start[end] as usize {
                            into.push((Upwind::Cell(slot_cell[index[e] as usize]), q[e].to_f64()));
                        }
                        segment_links[cell]
                            .extend((first..end).map(|g| segment_start[g + 1] - segment_start[g]));
                    }
                }
                for e in node_split[node] as usize..node_start[node + 1] as usize {
                    into.push((Upwind::Boundary(node_from[e]), node_flow[e].to_f64()));
                }
            }
        }
        let mut offsets: Vec<usize> = self.wavefronts.iter().map(|w| w.start as usize).collect();
        offsets.push(c);
        let node_in_flows = match &self.node_in_flow {
            Some(q) => download(&self.device, q, 0..self.nodes, "the nodes' in-flows")?,
            None => Vec::new(),
        };
        Ok(FlowsView {
            cells: slot_cell,
            offsets,
            in_flows,
            continuity,
            segment_links,
            source,
            node_in_flows,
            out_flows,
        })
    }
}
