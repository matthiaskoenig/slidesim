//! The lumen of each voxel of a phase ([`LumenMap`]): the vessel pieces of the phase's trees whose
//! concentration is that of the voxel's lumen of the phase, from the pieces the clipping put in
//! each voxel.

use contracts::Phase;
use rayon::prelude::*;

use crate::fractions::lumen_of;
use crate::transport::plan::NONE;
use crate::{Grid, PerfusionProblem, VesselGraph};

/// The lumen of the voxels of a grid of one phase ([`LumenMap::of`]): the blood's, of the trees
/// A, P and V, or the bile's, of the biliary tree B. The vessel pieces of the phase's graph lie
/// each in the voxel of its midpoint (or outside the box); a voxel holding pieces makes a group
/// of them, the group's lumen their storage-weighted mean concentration
/// ([`LumenMap::concentration`]). Every voxel with lumen of the phase (its share above 0,
/// [`LumenMap::share_of`]) takes a group: its own pieces where it holds some, else those of the
/// voxel holding pieces nearest it through voxels with lumen of the phase. The search is
/// breadth-first over the 26 neighbours of a voxel from every voxel holding pieces at once, a
/// level per step; a voxel reached in a step from several takes the one whose voxel holding
/// pieces is the nearest by the distance between the voxels' centres, of equals the lowest
/// voxel. A wide vessel so lends each wall voxel the pieces of its cross-section's middle voxel
/// (not those of the voxel holding pieces one step along the vessel, as many steps away). A
/// voxel with lumen the search does not reach (its lumen touches no voxel holding pieces) takes
/// no group, its lumen concentration 0.
///
/// A voxel's lumen `1 - t` is that of every tree of the vessel set ([`crate::Fractions`]): B's
/// share of it ([`crate::Fractions::bile_lumen`]) is the bile's, the rest the blood's, so the
/// two phases' shares of a voxel add up to its lumen and B's lumen counts in the MRI's lumen
/// term at the bile's concentration, never at the blood's. In a study without the bile phase
/// B's lumen holds no agent: no map counts it.
///
/// The default map is empty: no pieces, no voxel with lumen. The arrays, which a device takes as
/// they are but for the voxels, by their positions inside its slab: the voxels holding pieces
/// ascending (their positions in the whole grid, `u64`), each a group, and their pieces in
/// compressed rows, ascending within each; the voxels with lumen ascending (`u64`), each with its
/// share and its group (`u32::MAX` where it has none).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LumenMap {
    /// The voxels holding pieces, ascending: group `g` is the pieces of `piece_voxels[g]`.
    piece_voxels: Vec<u64>,
    /// The pieces of group `g` are `pieces[offsets[g]..offsets[g + 1]]`.
    offsets: Vec<u32>,
    /// The pieces of the groups, ascending within each.
    pieces: Vec<u32>,
    /// The pieces outside the box, ascending.
    outside: Vec<u32>,
    /// The storage (lumen volume) of each piece in um^3.
    storage: Vec<f64>,
    /// The voxels with lumen, ascending.
    voxels: Vec<u64>,
    /// The share of each voxel with lumen the phase's lumen fills, above 0.
    shares: Vec<f32>,
    /// The group of each voxel with lumen, `u32::MAX` where the search does not reach it.
    groups: Vec<u32>,
}

impl LumenMap {
    /// The lumen map of the phase of `problem` ([`PerfusionProblem::phase`]) from its graph and
    /// its fractions ([`LumenMap::new`]): of the blood each voxel's lumen but B's share of it, of
    /// the bile B's share ([`crate::Fractions::bile_lumen`]), each piece's storage its volume. On
    /// the threads of the rayon pool it is called in; the same on any number of them. A phase
    /// whose graph has no pieces (beads, a lobule) has none: the default map, its voxels' lumen
    /// (a lobule's veins and its outside) no lumen of a tree.
    pub fn of(problem: &PerfusionProblem) -> LumenMap {
        if problem.graph.nodes.is_empty() {
            return LumenMap::default();
        }
        let fractions = &problem.fractions;
        let lumen: Vec<(u64, f32)> = match problem.phase {
            // The lumen and B's share of it are multiples of 1/64, so the blood's share is exact.
            Phase::Blood => (fractions.lumen_samples().par_iter().enumerate())
                .filter(|&(_, &m)| m > 0)
                .filter_map(|(v, &m)| {
                    let share = lumen_of(m) - fractions.bile_lumen_of(v as u64);
                    (share > 0.0).then_some((v as u64, share))
                })
                .collect(),
            Phase::Bile => fractions.bile_lumen(),
        };
        let graph = &problem.graph;
        let storage: Vec<f64> = graph.nodes.iter().map(|n| n.volume_um3).collect();
        LumenMap::new(graph, &problem.grid, &lumen, &storage)
    }

    /// The lumen of the voxels `lumen` of `grid` (each voxel with lumen, ascending, with the
    /// share of it the lumen fills, above 0), from the pieces of `graph` with their storages
    /// `storage` (um^3, a value per node), on the threads of the rayon pool it is called in; the
    /// same on any number of them.
    ///
    /// # Panics
    ///
    /// Where `storage` has no value per node, or `lumen` is not ascending.
    pub fn new(
        graph: &VesselGraph,
        grid: &Grid,
        lumen: &[(u64, f32)],
        storage: &[f64],
    ) -> LumenMap {
        assert_eq!(storage.len(), graph.nodes.len(), "a storage per node");
        assert!(
            lumen.windows(2).all(|w| w[0].0 < w[1].0),
            "the voxels with lumen ascending"
        );
        let mut held: Vec<(u64, u32)> = Vec::with_capacity(graph.nodes.len());
        let mut outside = Vec::new();
        for (n, node) in graph.nodes.iter().enumerate() {
            match node.voxel {
                Some(v) => held.push((v, n as u32)),
                None => outside.push(n as u32),
            }
        }
        // Stable: the pieces of a voxel stay ascending.
        held.sort_by_key(|&(v, _)| v);
        let (mut piece_voxels, mut offsets) = (Vec::new(), vec![0u32]);
        let pieces: Vec<u32> = held.iter().map(|&(_, n)| n).collect();
        for (i, &(v, _)) in held.iter().enumerate() {
            if piece_voxels.last() != Some(&v) {
                if !piece_voxels.is_empty() {
                    offsets.push(i as u32);
                }
                piece_voxels.push(v);
            }
        }
        if !piece_voxels.is_empty() {
            offsets.push(pieces.len() as u32);
        }
        let (voxels, shares): (Vec<u64>, Vec<f32>) = lumen.par_iter().copied().unzip();
        let groups = search(grid, &piece_voxels, &voxels);
        LumenMap {
            piece_voxels,
            offsets,
            pieces,
            outside,
            storage: storage.to_vec(),
            voxels,
            shares,
            groups,
        }
    }

    /// The voxels with lumen, ascending.
    pub fn lumen_voxels(&self) -> &[u64] {
        &self.voxels
    }

    /// The share of each voxel with lumen ([`LumenMap::lumen_voxels`]) the phase's lumen fills.
    pub fn lumen_shares(&self) -> &[f32] {
        &self.shares
    }

    /// The share of the voxel `voxel` (its index, [`Grid::index`]) the phase's lumen fills, 0
    /// where it has none.
    pub fn share_of(&self, voxel: u64) -> f64 {
        match self.voxels.binary_search(&voxel) {
            Ok(l) => f64::from(self.shares[l]),
            Err(_) => 0.0,
        }
    }

    /// The share of the voxel `voxel` the phase's lumen fills and its group: `None` where it has
    /// no lumen of the phase, the group `None` where the search does not reach it.
    pub fn lumen_of(&self, voxel: u64) -> Option<(f64, Option<u32>)> {
        let l = self.voxels.binary_search(&voxel).ok()?;
        let g = self.groups[l];
        Some((f64::from(self.shares[l]), (g != NONE).then_some(g)))
    }

    /// The voxels with lumen the search does not reach, whose lumen counts with concentration 0.
    pub fn unreached(&self) -> u64 {
        self.groups.iter().filter(|&&g| g == NONE).count() as u64
    }

    /// The group of the voxel `voxel` (its index, [`Grid::index`]): `None` where it has no lumen
    /// or the search does not reach it.
    pub fn group_of(&self, voxel: u64) -> Option<u32> {
        let l = self.voxels.binary_search(&voxel).ok()?;
        let g = self.groups[l];
        (g != NONE).then_some(g)
    }

    /// The pieces the clipping put in the voxel `voxel`, ascending; none for a voxel holding
    /// none.
    pub fn pieces_of(&self, voxel: u64) -> &[u32] {
        match self.piece_voxels.binary_search(&voxel) {
            Ok(g) => self.group(g as u32),
            Err(_) => &[],
        }
    }

    /// The pieces outside the box, ascending: they lie in no voxel.
    pub fn outside(&self) -> &[u32] {
        &self.outside
    }

    /// The storage of each piece in um^3.
    pub fn storage(&self) -> &[f64] {
        &self.storage
    }

    /// The groups: one per voxel holding pieces, in the order of those voxels.
    pub fn groups(&self) -> usize {
        self.piece_voxels.len()
    }

    /// The group of the pieces the clipping put in the voxel `voxel`, `None` where it holds
    /// none.
    pub(crate) fn piece_group(&self, voxel: u64) -> Option<u32> {
        self.piece_voxels
            .binary_search(&voxel)
            .ok()
            .map(|g| g as u32)
    }

    /// The voxels holding pieces, ascending: a group each.
    pub(crate) fn piece_voxels(&self) -> &[u64] {
        &self.piece_voxels
    }

    /// Where the pieces of each group start among [`LumenMap::pieces`], and the end of the last.
    pub(crate) fn offsets(&self) -> &[u32] {
        &self.offsets
    }

    /// The pieces of the groups, ascending within each.
    pub(crate) fn pieces(&self) -> &[u32] {
        &self.pieces
    }

    /// The group of each voxel with lumen ([`LumenMap::lumen_voxels`]), `u32::MAX` where it has
    /// none.
    pub(crate) fn voxel_groups(&self) -> &[u32] {
        &self.groups
    }

    /// The pieces of the group `group`, ascending.
    pub(crate) fn group(&self, group: u32) -> &[u32] {
        let g = group as usize;
        &self.pieces[self.offsets[g] as usize..self.offsets[g + 1] as usize]
    }

    /// The lumen concentration of the group `group` with the concentrations `nodes` of the
    /// pieces (mM, a value per node): `sum S_n u_n / sum S_n` over its pieces, each sum in their
    /// order.
    pub fn concentration(&self, group: u32, nodes: &[f64]) -> f64 {
        let (mut amount, mut volume) = (0.0, 0.0);
        for &n in self.group(group) {
            let s = self.storage[n as usize];
            amount += s * nodes[n as usize];
            volume += s;
        }
        amount / volume
    }
}

/// The group of each of the voxels with lumen `voxels` (ascending) of `grid`: the search of
/// [`LumenMap`] from the voxels holding pieces `sources` (ascending; group `g` is `sources[g]`).
/// Each step keeps per voxel with lumen the best offer so far, a key of the squared distance to
/// the group's voxel and the group (an atomic minimum, the same whatever the order of the
/// offers), so the search holds 13 bytes per voxel with lumen and its frontier.
fn search(grid: &Grid, sources: &[u64], voxels: &[u64]) -> Vec<u32> {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

    let lumen = |v: u64| voxels.binary_search(&v).ok();
    let mut groups = vec![NONE; voxels.len()];
    let mut frontier: Vec<(u64, u32)> = (sources.iter().enumerate())
        .map(|(g, &v)| (v, g as u32))
        .collect();
    for &(v, g) in &frontier {
        if let Some(l) = lumen(v) {
            groups[l] = g;
        }
    }
    let best: Vec<AtomicU64> = (0..voxels.len())
        .map(|_| AtomicU64::new(u64::MAX))
        .collect();
    let claimed: Vec<AtomicBool> = (0..voxels.len()).map(|_| AtomicBool::new(false)).collect();
    let dims = grid.dims;
    // The neighbours with lumen not yet reached of the frontier's voxel `v` of the group `g`,
    // each with its offer's key: the squared distance to the group's voxel (saturating at
    // 2^32 - 1: offers as far apart tie on the group) above the group.
    let neighbours = |v: u64, g: u32, groups: &[u32], each: &mut dyn FnMut(usize, u64)| {
        let [i, j, k] = grid.ijk(v as usize);
        let source = grid.ijk(sources[g as usize] as usize);
        for dk in -1i64..=1 {
            for dj in -1i64..=1 {
                for di in -1i64..=1 {
                    let n = [i as i64 + di, j as i64 + dj, k as i64 + dk];
                    if (n == [i as i64, j as i64, k as i64])
                        || (0..3).any(|a| n[a] < 0 || n[a] >= dims[a] as i64)
                    {
                        continue;
                    }
                    let n = n.map(|c| c as usize);
                    let Some(l) = lumen(grid.index(n) as u64) else {
                        continue;
                    };
                    if groups[l] == NONE {
                        let d2: u64 = (0..3)
                            .map(|a| (n[a] as i64 - source[a] as i64).pow(2) as u64)
                            .sum();
                        each(l, (d2.min(u64::from(u32::MAX)) << 32) | u64::from(g));
                    }
                }
            }
        }
    };
    while !frontier.is_empty() {
        let taken = &groups;
        // Each voxel of the frontier offers its group to its neighbours: the nearest group's
        // voxel takes each, of equals the lowest (the least key).
        frontier.par_iter().for_each(|&(v, g)| {
            neighbours(v, g, taken, &mut |l, key| {
                best[l].fetch_min(key, Relaxed);
            });
        });
        // The voxels reached in this step, each once.
        let mut reached: Vec<u32> = (frontier.par_iter())
            .flat_map_iter(|&(v, g)| {
                let mut reached = Vec::new();
                neighbours(v, g, taken, &mut |l, _| {
                    if !claimed[l].swap(true, Relaxed) {
                        reached.push(l as u32);
                    }
                });
                reached
            })
            .collect();
        reached.par_sort_unstable();
        for &l in &reached {
            groups[l as usize] = best[l as usize].load(Relaxed) as u32;
        }
        frontier = (reached.iter())
            .map(|&l| (voxels[l as usize], groups[l as usize]))
            .collect();
    }
    groups
}
