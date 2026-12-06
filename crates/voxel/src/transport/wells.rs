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
use crate::Wells;

/// A link of a well between its node and a voxel of its ball, with its flow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct WellLink {
    /// The well, by its index in [`crate::Wells::wells`].
    pub(crate) well: u32,
    /// The voxel (its linear index).
    pub(crate) voxel: u32,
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
    /// The voxel of each tissue cell.
    pub(crate) voxel_of: Vec<u32>,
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
        let voxel_of: Vec<u32> = (voxel_cell.par_iter().enumerate())
            .filter(|&(_, &c)| c != NONE)
            .map(|(v, _)| v as u32)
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

    /// Calls `f` with each link of the voxel `v` of the tissue fraction `tissue`, in the order of
    /// the wells.
    pub(crate) fn of_voxel(&self, v: usize, tissue: f32, mut f: impl FnMut(WellLink)) {
        let wells = self.wells.wells();
        self.wells.for_each_covering(v, tissue, |w, g| {
            f(WellLink {
                well: w as u32,
                voxel: v as u32,
                node: wells[w].node,
                q: self.q(w, v, g),
            })
        });
    }

    /// Calls `f` with each link of the well `w` with the voxels' tissue fractions `tissue`, in the
    /// order of its voxels.
    pub(crate) fn of_well(&self, w: usize, tissue: &[f32], mut f: impl FnMut(WellLink)) {
        let node = self.wells.wells()[w].node;
        self.wells.for_each_link(w, tissue, |v, g| {
            f(WellLink {
                well: w as u32,
                voxel: v as u32,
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
    /// ball besides (below [`PlanWells::box_rows`]).
    pub(crate) fn of_well_in_rows(
        &self,
        w: usize,
        tissue: &[f32],
        mut f: impl FnMut(usize, WellLink),
    ) {
        let node = self.wells.wells()[w].node;
        self.wells.for_each_link_in_rows(w, tissue, |row, v, g| {
            f(
                row,
                WellLink {
                    well: w as u32,
                    voxel: v as u32,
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
    pub(crate) fn of_node(&self, n: usize, tissue: &[f32], mut f: impl FnMut(WellLink)) {
        for &w in self.wells_of_node(n) {
            self.of_well(w as usize, tissue, &mut f);
        }
    }

    /// Calls `f` with each well link of the cell `c` in the order of its row, and whether the
    /// cell is the link's node.
    pub(crate) fn of_cell(&self, c: usize, tissue: &[f32], mut f: impl FnMut(WellLink, bool)) {
        if c < self.tissue_cells {
            let v = self.voxel_of[c] as usize;
            self.of_voxel(v, tissue[v], |link| f(link, false));
        } else {
            self.of_node(c - self.tissue_cells, tissue, |link| f(link, true));
        }
    }
}

/// The sum of `rows` in the shape of a tree, the shape in which a node sums its well links' terms
/// over the rows of its ball ([`crate::transport::sweep`]), and which a device repeats: while
/// more than one value is left, the values are added in pairs, the first and the second, the
/// third and the fourth and so on, an odd last carried up unchanged; 0 for no rows.
///
/// The pairs of each round join aligned blocks of `2^k` rows, so the tree is that of a split at
/// the largest power of two below the count, its two sides summed alike.
pub(crate) fn row_tree_sum(rows: &[f64]) -> f64 {
    match rows.len() {
        0 => 0.0,
        1 => rows[0],
        n => {
            let half = 1 << (usize::BITS - 1 - (n - 1).leading_zeros());
            row_tree_sum(&rows[..half]) + row_tree_sum(&rows[half..])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::row_tree_sum;

    /// The sum of `rows` by its definition: rounds of pairs, an odd last carried up.
    fn by_rounds(rows: &[f64]) -> f64 {
        let mut values = rows.to_vec();
        if values.is_empty() {
            return 0.0;
        }
        while values.len() > 1 {
            values = values
                .chunks(2)
                .map(|pair| {
                    if pair.len() == 2 {
                        pair[0] + pair[1]
                    } else {
                        pair[0]
                    }
                })
                .collect();
        }
        values[0]
    }

    #[test]
    fn the_row_tree_sum_adds_pairs_round_by_round_bit_for_bit() {
        // Values over many decades, so that a different grouping rounds differently.
        let values: Vec<f64> = (0..300u32)
            .map(|i| {
                let x = f64::from(i.wrapping_mul(2_654_435_761) % 1000) + 0.1;
                x * 10f64.powi((i % 17) as i32 - 8)
            })
            .collect();
        for n in 0..values.len() {
            let rows = &values[..n];
            assert_eq!(
                row_tree_sum(rows).to_bits(),
                by_rounds(rows).to_bits(),
                "{n} rows"
            );
        }
        assert_eq!(
            row_tree_sum(&[1.0, 2.0, 3.0, 4.0, 5.0]),
            ((1.0 + 2.0) + (3.0 + 4.0)) + 5.0
        );
    }
}
