//! The flows of the transport on the device read back in the order of the cells
//! ([`DeviceFlows::view`]), to compare with the host's plan.

use contracts::Precision;

use super::{
    BALL, DeviceFlows, FACES, Flows, FlowsIn, NODE, SLOT_BEADS, WalkedLinks, download, slot_tissue,
};
use crate::VoxelError;
use crate::cuda::Real;
use crate::cuda::memory::BEAD_GROUP;
use crate::cuda::wells::LINK_INSIDE_BITS;
use crate::partition::ALIGN;
use crate::reduce;
use crate::transport::plan::NONE;
use crate::wells::{link_flow_single, segment_count, weight};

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
    /// In single precision the flows of each cell's links out of it into the balls' nodes in
    /// um^3/s as the cell finds them, with which it books their amounts itself, in the order of
    /// the wells; empty in double and without wells.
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

/// The well links of the flows as the sweep finds them, read back by slot
/// ([`Flows::well_links`]).
struct LinksView {
    /// Per slot the links into its tissue cell: the node's slot and the flow, in the order of the
    /// wells.
    into_cells: Vec<Vec<(u32, f64)>>,
    /// Per well the links out of the tissue cells into its node: the cell's slot and the flow, in
    /// the order of the voxels (the rows of its box, each left to right).
    into_nodes: Vec<Vec<(u32, f64)>>,
    /// Per well the number of its links into its node per segment of its box's rows
    /// ([`crate::wells::segments`]), its rows in their order.
    segments: Vec<Vec<u32>>,
    /// In single precision per slot the flows of the links out of its tissue cell, in the order
    /// of the wells; empty in double.
    out_of_cells: Vec<Vec<f64>>,
}

impl<R: Real> Flows<R> {
    /// The well links of the flows found with `walked` (of `wells` wells) as the sweep finds
    /// them: each tissue cell's from the compact table by slot (the flows', or one made for the
    /// readback where the sweep walks the bins, [`Flows::walked_table`]), each flow from the
    /// pressures and the ball as the sweep's kernels compute it (in double `g (p_n - p_v)`, in
    /// single `link_flow_single` from the pressures' pairs of floats), rounded to `REAL`.
    ///
    /// Errors: [`VoxelError::Cuda`] where NVRTC, an allocation, a launch or a copy fails.
    fn well_links(
        &self,
        walked: &WalkedLinks,
        wells: usize,
        word: &[u32],
        voxel: &[u32],
    ) -> Result<LinksView, VoxelError> {
        let d = &self.device;
        let what = "the well links from the device";
        let made = self.walked_table(walked, wells, word)?;
        let table = made.as_ref().or(walked.table.as_ref()).ok_or_else(|| {
            VoxelError::Cuda("the flows' well links have no compact table to read".into())
        })?;
        let c = self.cells;
        let start = download(d, &table.start, 0..c + 1, what)?;
        let entry = download(d, &table.entry, 0..start[c] as usize, what)?;
        let voxels = self.sizes.voxels as usize;
        let pressure = download(d, &walked.pressure, 0..voxels, what)?;
        let well_p = download(d, &walked.well_p, 0..wells, what)?;
        let balls = walked.wells.balls(d)?;
        let single = R::PRECISION == Precision::Single;
        let gw = match single {
            true => download(d, &walked.gw, 0..wells, what)?,
            false => Vec::new(),
        };
        // A pressure as the walk holds it in single precision: its pair of floats in its word.
        let pair = |p: f64| {
            let bits = p.to_bits();
            (
                f32::from_bits(bits as u32),
                f32::from_bits((bits >> 32) as u32),
            )
        };
        let [nx, ny, _] = self.sizes.dims;
        let mut view = LinksView {
            into_cells: vec![Vec::new(); c],
            into_nodes: vec![Vec::new(); wells],
            segments: Vec::with_capacity(wells),
            out_of_cells: vec![Vec::new(); if single { c } else { 0 }],
        };
        for s in 0..c {
            if word[s] & NODE != 0 {
                continue;
            }
            let (v, t) = (voxel[s] as usize, slot_tissue(word[s]));
            for &e in &entry[start[s] as usize..start[s + 1] as usize] {
                let (w, inside) = ((e >> LINK_INSIDE_BITS) as usize, e & 0xff);
                let b = &balls[w];
                let q = match single {
                    true => f64::from(link_flow_single(
                        gw[w],
                        inside,
                        t,
                        pair(well_p[w]),
                        pair(pressure[v]),
                    )),
                    false => {
                        b.conductance * weight(inside, t) / b.weight * (well_p[w] - pressure[v])
                    }
                };
                let held = |q: f64| R::from_f64(q).to_f64();
                if q > 0.0 {
                    let slot = self.node_slot[b.node as usize];
                    view.into_cells[s].push((slot, held(q)));
                } else if q < 0.0 {
                    view.into_nodes[w].push((s as u32, held(-q)));
                    if single {
                        view.out_of_cells[s].push(held(-q));
                    }
                }
            }
        }
        // Each well's links into its node in the order of the voxels, counted per segment of its
        // box's rows.
        for (w, b) in balls.iter().enumerate() {
            let links = &mut view.into_nodes[w];
            links.sort_by_key(|&(s, _)| voxel[s as usize]);
            let [ox, oy, oz] = b.origin.map(|n| n as usize);
            let per_row = segment_count(ox, b.size[0] as usize);
            let rows = (b.size[1] * b.size[2]) as usize;
            let mut counts = vec![0u32; rows * per_row];
            for &(s, _) in links.iter() {
                let v = voxel[s as usize] as usize;
                let (y, z) = (v / nx % ny - oy, v / (nx * ny) - oz);
                let row = y + b.size[1] as usize * z;
                counts[row * per_row + (v % nx) / ALIGN - ox / ALIGN] += 1;
            }
            view.segments.push(counts);
        }
        Ok(view)
    }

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
        let links = match &self.wells {
            Some(w) => {
                let links = self.well_links(&w.links, w.count, &word, &voxel)?;
                Some((
                    links,
                    download(d, &w.node_start, 0..n + 1, what)?,
                    download(d, &w.node_wells, 0..w.count, what)?,
                ))
            }
            None => None,
        };
        let mut out_flows = Vec::new();
        if let Some((links, ..)) = &links
            && !links.out_of_cells.is_empty()
        {
            out_flows = vec![Vec::new(); c];
            for (s, flows) in links.out_of_cells.iter().enumerate() {
                out_flows[slot_cell[s] as usize].clone_from(flows);
            }
        }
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
                if let Some((links, ..)) = &links {
                    for &(from, q) in &links.into_cells[s] {
                        into.push((Upwind::Cell(slot_cell[from as usize]), q));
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
                if let (true, Some((links, node_well_start, node_wells))) = (w & BALL != 0, &links)
                {
                    for &well in &node_wells
                        [node_well_start[node] as usize..node_well_start[node + 1] as usize]
                    {
                        for &(from, q) in &links.into_nodes[well as usize] {
                            into.push((Upwind::Cell(slot_cell[from as usize]), q));
                        }
                        segment_links[cell].extend_from_slice(&links.segments[well as usize]);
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
