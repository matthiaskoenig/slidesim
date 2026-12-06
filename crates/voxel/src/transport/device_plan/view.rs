//! The flows of the transport on the device read back in the order of the cells
//! ([`DeviceFlows::view`]), to compare with the host's plan.

use super::{BALL, BEAD, DeviceFlows, FACES, Flows, FlowsIn, NODE, download};
use crate::VoxelError;
use crate::cuda::Real;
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
        let nb = download(d, &self.nb, 0..FACES * c, what)?;
        let flow = download(d, &self.flow, 0..3 * c, what)?;
        let residual = download(d, &self.residual, 0..c, what)?;
        let bn = self.bound_of_host.len();
        let bound_flow = download(d, &self.bound_flow, 0..bn, what)?;
        let n = self.nodes;
        let node_start = download(d, &self.node_start, 0..n + 1, what)?;
        let node_split = download(d, &self.node_split, 0..n, what)?;
        let entries = node_start.last().copied().unwrap_or(0) as usize;
        let node_from = download(d, &self.node_from, 0..entries, what)?;
        let node_flow = download(d, &self.node_flow, 0..entries, what)?;
        let links = match &self.wells {
            Some(w) => {
                let csr = &w.csr;
                let rows = csr.row_start.slice.len();
                let row_start = download(d, &csr.row_start, 0..rows, what)?;
                let total = *row_start.last().unwrap_or(&0) as usize;
                Some((
                    download(d, &csr.start, 0..c + 1, what)?,
                    download(d, &csr.index, 0..total, what)?,
                    download(d, &csr.flow, 0..total, what)?,
                    row_start,
                    download(d, &w.rows, 0..w.count, what)?,
                    download(d, &w.node_start, 0..n + 1, what)?,
                    download(d, &w.node_wells, 0..w.count, what)?,
                ))
            }
            None => None,
        };
        let slot_cell = self.slot_cells();
        let mut in_flows = vec![Vec::new(); c];
        let mut continuity = vec![0.0; c];
        for s in 0..c {
            let cell = slot_cell[s] as usize;
            continuity[cell] = residual[s].to_f64();
            let w = word[s];
            let into = &mut in_flows[cell];
            if w & NODE == 0 {
                for k in 0..FACES {
                    let other = nb[k * c + s];
                    if other >= BEAD {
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
                for k in 0..FACES {
                    let other = nb[k * c + s];
                    if other == NONE || other < BEAD {
                        continue;
                    }
                    let f = (other & !BEAD) as usize;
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
                if let (true, Some((_, index, q, row_start, rows, node_well_start, node_wells))) =
                    (w & BALL != 0, &links)
                {
                    for &well in &node_wells
                        [node_well_start[node] as usize..node_well_start[node + 1] as usize]
                    {
                        let r = rows[well as usize];
                        let (first, end) = (r.first as usize, (r.first + r.count) as usize);
                        for e in row_start[first] as usize..row_start[end] as usize {
                            into.push((Upwind::Cell(slot_cell[index[e] as usize]), q[e].to_f64()));
                        }
                    }
                }
                for e in node_split[node] as usize..node_start[node + 1] as usize {
                    into.push((Upwind::Boundary(node_from[e]), node_flow[e].to_f64()));
                }
            }
        }
        let mut offsets: Vec<usize> = self.wavefronts.iter().map(|w| w.start as usize).collect();
        offsets.push(c);
        Ok(FlowsView {
            cells: slot_cell,
            offsets,
            in_flows,
            continuity,
        })
    }
}
