//! The well links of a transport plan in the trees mode ([`PlanWells`]): each link between a
//! terminal node and a voxel of its ball found from the wells' balls ([`crate::Wells`]), its flow
//! computed where it is used, none stored.
//!
//! A well link is a face as an explicit one was: oriented with its flow `q = g (p_node -
//! p_voxel)` (the perfusion's, from the link's conductance `g` and the pressures), first-order
//! upwind, without diffusion; the node its upwind cell where the flow runs from it or nothing
//! flows. A cell's row of faces runs over its tissue faces and its edges, then its well links,
//! then its boundary faces: a voxel's well links in the order of the wells
//! ([`crate::Wells::for_each_covering`]), a node's over its wells in their order and each well's
//! voxels in theirs ([`crate::Wells::for_each_link`]), the order the explicit well links had.

use std::sync::Arc;

use rayon::prelude::*;

use super::plan::NONE;
use crate::wells::{link_flow_single, split_pressure};
use crate::{Fractions, Wells};

/// A link of a well between its node and a voxel of its ball, with its flow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct WellLink {
    /// The well, by its index in [`crate::Wells::wells`].
    pub(crate) well: u32,
    /// The voxel (its position in the whole grid, 64-bit).
    pub(crate) voxel: u64,
    /// The well's node, by its index in the graph's nodes.
    pub(crate) node: u32,
    /// The flow from the node into the voxel in um^3/s, 0 where the field is not advected.
    pub(crate) q: f64,
}

impl WellLink {
    /// Whether the node is the link's upwind cell: where the flow runs from it or nothing flows.
    pub(crate) fn node_up(&self) -> bool {
        self.q >= 0.0 || self.q.is_nan()
    }

    /// The flow from the upwind cell to the downwind one, `|q|` (0 where `q` is no number).
    pub(crate) fn flow(&self) -> f64 {
        if self.q > 0.0 {
            self.q
        } else if self.q < 0.0 {
            -self.q
        } else {
            0.0
        }
    }

    /// The flux of the link into the cell of the voxel (`node` false) or of the node (`node`
    /// true) for the flux `flux` from its upwind cell to its downwind one.
    pub(crate) fn flux_into(&self, node: bool, flux: f64) -> f64 {
        if node == self.node_up() { -flux } else { flux }
    }
}

/// The well links of a plan: the wells, the pressures their links' flows follow from, the voxel
/// of each tissue cell and the wells of each node.
#[derive(Debug, Clone)]
pub(crate) struct PlanWells {
    /// The wells.
    pub(crate) wells: Arc<Wells>,
    /// Whether the field is advected: the links carry their flows, else none.
    pub(crate) advected: bool,
    /// The pressure of each well's node in Pa (none without advection).
    pub(crate) node_pa: Vec<f64>,
    /// The pressure of each voxel in Pa, the perfusion's, shared with it (none without
    /// advection).
    pub(crate) tissue_pa: Arc<[f64]>,
    /// The number of tissue cells, the first cells: a node `n`'s cell is `tissue_cells + n`.
    pub(crate) tissue_cells: usize,
    /// The voxel of each tissue cell, its position in the whole grid.
    pub(crate) voxel_of: Vec<u64>,
    /// Where each node's wells start in `node_wells`, and their end.
    pub(crate) node_offsets: Vec<u32>,
    /// The wells of each node, in their order.
    pub(crate) node_wells: Vec<u32>,
}

impl PlanWells {
    /// The well links of `wells` with the cell of each voxel `voxel_cell` (the tissue cells the
    /// first `tissue_cells`, in the order of the voxels), `nodes` nodes, and, where `advected`,
    /// the pressures of the nodes `node_pa` and of the voxels `tissue_pa` (the perfusion's).
    pub(crate) fn new(
        wells: Arc<Wells>,
        voxel_cell: &[u32],
        tissue_cells: usize,
        nodes: usize,
        pressures: Option<(&[f64], &Arc<[f64]>)>,
    ) -> PlanWells {
        let voxel_of: Vec<u64> = (voxel_cell.par_iter().enumerate())
            .filter(|&(_, &c)| c != NONE)
            .map(|(v, _)| v as u64)
            .collect();
        assert_eq!(voxel_of.len(), tissue_cells, "a voxel per tissue cell");
        let (node_offsets, node_wells) = wells.by_node(nodes);
        let (advected, node_pa, tissue_pa) = match pressures {
            Some((node_pa, tissue_pa)) => (
                true,
                (wells.wells().iter())
                    .map(|w| node_pa[w.node as usize])
                    .collect(),
                Arc::clone(tissue_pa),
            ),
            None => (false, Vec::new(), Arc::default()),
        };
        PlanWells {
            wells,
            advected,
            node_pa,
            tissue_pa,
            tissue_cells,
            voxel_of,
            node_offsets,
            node_wells,
        }
    }

    /// The flow of the link of well `w` of the conductance `g` into voxel `v`, `g (p_node -
    /// p_voxel)`; 0 without advection.
    fn q(&self, w: usize, v: usize, g: f64) -> f64 {
        if self.advected {
            g * (self.node_pa[w] - self.tissue_pa[v])
        } else {
            0.0
        }
    }

    /// The flow from its node into the voxel `v` of the link of the well `w` in single precision
    /// ([`crate::wells::link_flow_single`]), its samples `inside` the ball and the tissue fraction
    /// `t` (above 0): as f64; 0 without advection.
    fn q_single(&self, w: usize, v: usize, inside: u32, t: f32) -> f64 {
        if !self.advected {
            return 0.0;
        }
        let pn = split_pressure(self.node_pa[w]);
        let pv = split_pressure(self.tissue_pa[v]);
        f64::from(link_flow_single(self.wells.gw_single(w), inside, t, pn, pv))
    }

    /// [`PlanWells::of_voxel`] with the flows of single precision ([`PlanWells::q_single`]).
    pub(crate) fn of_voxel_single(&self, v: usize, tissue: f32, mut f: impl FnMut(WellLink)) {
        let wells = self.wells.wells();
        self.wells.for_each_covering_inside(v, tissue, |w, inside| {
            f(WellLink {
                well: w as u32,
                voxel: v as u64,
                node: wells[w].node,
                q: self.q_single(w, v, inside, tissue),
            })
        });
    }

    /// [`PlanWells::of_well_in_segments`] with the flows of single precision
    /// ([`PlanWells::q_single`]).
    pub(crate) fn of_well_in_segments_single(
        &self,
        w: usize,
        fractions: &Fractions,
        mut f: impl FnMut(usize, usize, WellLink),
    ) {
        let node = self.wells.wells()[w].node;
        self.wells
            .for_each_inside_in_segments(w, fractions, |row, segment, v, inside, t| {
                if t > 0.0 {
                    let q = self.q_single(w, v, inside, t);
                    let link = WellLink {
                        well: w as u32,
                        voxel: v as u64,
                        node,
                        q,
                    };
                    f(row, segment, link);
                }
            });
    }

    /// Calls `f` with each link of the voxel `v` of the tissue fraction `tissue`, in the order of
    /// the wells.
    pub(crate) fn of_voxel(&self, v: usize, tissue: f32, mut f: impl FnMut(WellLink)) {
        let wells = self.wells.wells();
        self.wells.for_each_covering(v, tissue, |w, g| {
            f(WellLink {
                well: w as u32,
                voxel: v as u64,
                node: wells[w].node,
                q: self.q(w, v, g),
            })
        });
    }

    /// Calls `f` with each link of the well `w` with the voxels' tissue fractions of `fractions`,
    /// in the order of its voxels.
    pub(crate) fn of_well(&self, w: usize, fractions: &Fractions, mut f: impl FnMut(WellLink)) {
        let node = self.wells.wells()[w].node;
        self.wells.for_each_link(w, fractions, |v, g| {
            f(WellLink {
                well: w as u32,
                voxel: v as u64,
                node,
                q: self.q(w, v, g),
            })
        });
    }

    /// The number of rows along x of the box of the well `w`'s ball ([`Wells::box_rows`]).
    pub(crate) fn box_rows(&self, w: usize) -> usize {
        self.wells.box_rows(w)
    }

    /// [`PlanWells::of_well`], calling `f` with the row of each link's voxel in the box of the
    /// ball (below [`PlanWells::box_rows`]) and its segment besides
    /// ([`Wells::for_each_link_in_segments`]).
    pub(crate) fn of_well_in_segments(
        &self,
        w: usize,
        fractions: &Fractions,
        mut f: impl FnMut(usize, usize, WellLink),
    ) {
        let node = self.wells.wells()[w].node;
        self.wells
            .for_each_link_in_segments(w, fractions, |row, segment, v, g| {
                f(
                    row,
                    segment,
                    WellLink {
                        well: w as u32,
                        voxel: v as u64,
                        node,
                        q: self.q(w, v, g),
                    },
                )
            });
    }

    /// The wells of the node `n`, in their order.
    pub(crate) fn wells_of_node(&self, n: usize) -> &[u32] {
        &self.node_wells[self.node_offsets[n] as usize..self.node_offsets[n + 1] as usize]
    }

    /// Calls `f` with each link of the node `n`: its wells in their order, each well's voxels in
    /// theirs.
    pub(crate) fn of_node(&self, n: usize, fractions: &Fractions, mut f: impl FnMut(WellLink)) {
        for &w in self.wells_of_node(n) {
            self.of_well(w as usize, fractions, &mut f);
        }
    }

    /// [`PlanWells::of_cell`] with the flows of single precision ([`PlanWells::q_single`]).
    pub(crate) fn of_cell_single(
        &self,
        c: usize,
        fractions: &Fractions,
        mut f: impl FnMut(WellLink, bool),
    ) {
        if c < self.tissue_cells {
            let v = self.voxel_of[c] as usize;
            self.of_voxel_single(v, fractions.tissue(v), |link| f(link, false));
        } else {
            for &w in self.wells_of_node(c - self.tissue_cells) {
                self.of_well_in_segments_single(w as usize, fractions, |_, _, link| f(link, true));
            }
        }
    }

    /// Calls `f` with each well link of the cell `c` in the order of its row, and whether the
    /// cell is the link's node.
    pub(crate) fn of_cell(
        &self,
        c: usize,
        fractions: &Fractions,
        mut f: impl FnMut(WellLink, bool),
    ) {
        if c < self.tissue_cells {
            let v = self.voxel_of[c] as usize;
            self.of_voxel(v, fractions.tissue(v), |link| f(link, false));
        } else {
            self.of_node(c - self.tissue_cells, fractions, |link| f(link, true));
        }
    }
}
