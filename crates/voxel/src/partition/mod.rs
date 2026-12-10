//! The partition of the voxel grid between several cards ([`Partition`]): slabs along one axis,
//! one per card, each cut again into blocks, every cut at a multiple of [`ALIGN`] voxels.
//!
//! A slab is a box of whole voxels, the layers `range` of the grid along the partition's axis
//! ([`Slab`]). The cuts sit at multiples of `ALIGN = 2^ALIGN_LEVELS` voxels, the levels of the
//! output and of the multigrid a card makes of its own slab, so that no voxel of those levels
//! straddles two cards. Inside a card the slab is cut again into `K` blocks by the same rule,
//! which the card sweeps as chains of their own. Part `p` of the `cards * K` parts is block
//! `p % K` of card `p / K`, the parts along the axis in this order.
//!
//! The cuts balance the tissue: the layers along the axis fall into groups of `ALIGN` (a shorter
//! remainder joins the last group), and each cut `k` of `n` parts falls after the group whose
//! prefix of the weights is closest to `k / n` of their sum ([`Partition::new`]). The weight of a
//! layer is its tissue cells ([`layer_weights`]). How many passes a sweep cut by a partition
//! needs is counted by [`passes`].
//!
//! The nodes of the trees are swept in the chain with the tissue, a copy on every part, or apart
//! from it ([`Partition::trees_apart`]): the A and P trees before the tissue of every part and
//! the V tree after it, each in its own pressure order, the links against that order read
//! across a cut.
//!
//! A voxel's position in the whole grid is 64-bit (the 20 um grid of the block holds 2.5e10
//! voxels), its position inside a slab 32-bit ([`Slab::local`], [`Slab::global`]): a partition
//! whose slab with its halo passes [`SLAB_VOXELS_MAX`] voxels is refused, naming the card.

pub mod emulate;
pub mod exchange;
pub mod passes;

use std::ops::Range;

use contracts::ContractError;
use rayon::prelude::*;
use vessels::TreeId;

pub use exchange::{Exchange, Gathered, HostExchange, Incoming, Outgoing, on_ranks};

use crate::transport::plan::free;
use crate::{PerfusionProblem, VoxelError};

/// The pyramid levels a card makes of its own slab: the output's levels `0..=ALIGN_LEVELS` and
/// the multigrid's levels below it; the cuts sit at multiples of `2^ALIGN_LEVELS` voxels.
pub const ALIGN_LEVELS: usize = 4;

/// The voxels the cuts of a partition sit at multiples of, `2^ALIGN_LEVELS` = 16: every part is
/// a run of whole groups of `ALIGN` layers (the last group of the grid with its remainder).
pub const ALIGN: usize = 1 << ALIGN_LEVELS;

/// The axis a run's partition cuts along by default: y, the fewest passes of a step on the data
/// of a run ([`emulate`]; the tables in `docs/methods/voxel/transport.md`, "Across several
/// cards"). The most passes of a step over the steps measured, in single and double precision
/// (5 cards, K blocks per card):
///
/// ```text
/// single / double             x, K = 1  y, K = 1  x, K = 4  y, K = 4
/// set 10 beads, 200 um          7 / 10    7 / 11   13 / 17   10 / 13
/// set 10 trees, 200 um          8 / 11    8 / 12   14 / 17   12 / 16
/// set 10 beads, 100 um          8 / 12    8 / 11         -   10 / 15
/// set 10 trees, 100 um         10 / 15    8 / 12         -   13 / 16
/// set 1000 trees, 100 um       10 / 16   11 / 15         -   11 / 15
/// ```
///
/// The axes differ little with one block per card, but for set 10 trees at 100 um, where y needs
/// fewer; with blocks y needs fewer throughout. The structural bound ([`passes`]) is far above
/// these on every axis.
pub const DEFAULT_AXIS: Axis = Axis::Y;

/// The most voxels a card's slab may hold with its halo ([`Slab::fits_32_bits`]): the positions
/// inside a slab are 32-bit on the device (those in the whole grid 64-bit), `u32::MAX` itself
/// left for the device's "none".
pub const SLAB_VOXELS_MAX: u64 = u32::MAX as u64;

/// The card of a run on one card, whose slab is the whole grid ([`Partition::whole`]): the card
/// the device's checks name and whose slab its positions are mapped into.
pub(crate) const ONE_CARD: usize = 0;

/// The slab of [`ONE_CARD`] of a grid of `dims` voxels, the whole grid, checked to hold its
/// positions in 32 bits ([`Slab::fits_32_bits`]): the check of a device's work before it
/// allocates, and the slab its voxels' positions are mapped into ([`Slab::local`]).
///
/// Errors: [`VoxelError::Capacity`] naming card 0 where the grid passes [`SLAB_VOXELS_MAX`].
pub(crate) fn one_card_slab(dims: [usize; 3]) -> Result<Slab, VoxelError> {
    let slab = Partition::whole(dims).slab(ONE_CARD);
    slab.fits_32_bits(ONE_CARD)?;
    Ok(slab)
}

/// Whether the nodes of `tree` are swept before the tissue where the trees are swept apart
/// ([`Partition::trees_apart`]): those of the inflow trees, A and P, whose flow runs into the
/// tissue; those of the draining trees, V and B, are swept after it.
pub fn swept_before(tree: TreeId) -> bool {
    matches!(tree, TreeId::A | TreeId::P)
}

/// An axis of the grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Axis {
    /// The first axis, the fastest of the voxels' linear index.
    X,
    /// The second axis.
    Y,
    /// The third axis, the slowest of the voxels' linear index.
    Z,
}

impl Axis {
    /// The three axes, x, y and z.
    pub const ALL: [Axis; 3] = [Axis::X, Axis::Y, Axis::Z];

    /// The index of the axis in a voxel's `[i, j, k]`: 0, 1 or 2.
    pub fn index(self) -> usize {
        match self {
            Axis::X => 0,
            Axis::Y => 1,
            Axis::Z => 2,
        }
    }

    /// The letter of the axis: `x`, `y` or `z`.
    pub fn letter(self) -> char {
        match self {
            Axis::X => 'x',
            Axis::Y => 'y',
            Axis::Z => 'z',
        }
    }
}

/// The tissue cells of the transport (the free voxels: some tissue, no bead) in each layer of
/// `problem`'s grid along `axis`, counted one layer along z at a time on the threads of the rayon
/// pool: the weights the cuts of a [`Partition`] balance.
pub fn layer_weights(problem: &PerfusionProblem, axis: Axis) -> Vec<u64> {
    let grid = &problem.grid;
    let [nx, ny, nz] = grid.dims;
    let a = axis.index();
    let layer = nx * ny;
    (0..nz)
        .into_par_iter()
        .fold(
            || vec![0u64; grid.dims[a]],
            |mut weights, k| {
                for v in k * layer..(k + 1) * layer {
                    if free(problem, v) {
                        let ijk = [v % nx, v / nx % ny, k];
                        weights[ijk[a]] += 1;
                    }
                }
                weights
            },
        )
        .reduce(
            || vec![0u64; grid.dims[a]],
            |mut sum, part| {
                sum.iter_mut().zip(part).for_each(|(s, p)| *s += p);
                sum
            },
        )
}

/// The cut of a grid into `cards * blocks` parts along one axis: a slab of whole layers per card,
/// each cut into `blocks` blocks, every cut at a multiple of [`ALIGN`] layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Partition {
    /// The voxels of the grid along x, y and z.
    dims: [usize; 3],
    /// The axis of the cuts.
    axis: Axis,
    /// The cards: the slabs.
    cards: usize,
    /// The blocks of each card.
    blocks: usize,
    /// The first layer of each part along the axis, and the end of the last: `parts + 1`.
    cuts: Vec<usize>,
    /// Whether the trees are swept apart from the tissue ([`Partition::trees_apart`]).
    trees_apart: bool,
}

/// The slab of one card: the layers `range` of the grid along `axis`, a box of whole voxels
/// without the halo of its neighbours.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Slab {
    /// The axis of the partition.
    pub axis: Axis,
    /// The layers of the slab along the axis.
    pub range: Range<usize>,
    /// The voxel of the grid at the slab's lower corner: `range.start` along the axis, 0 along
    /// the others.
    pub origin: [usize; 3],
    /// The voxels of the slab along x, y and z: `range.len()` along the axis, the grid's along the
    /// others.
    pub dims: [usize; 3],
    /// The voxels of the whole grid along x, y and z.
    pub grid: [usize; 3],
}

impl Slab {
    /// The voxels of the slab.
    pub fn voxels(&self) -> u64 {
        self.dims.iter().map(|&n| n as u64).product()
    }

    /// The voxels of the slab with its halo: a layer of its neighbour's along the axis below it
    /// and above it where it has one ([`Slab::halo_below`], [`Slab::halo_above`]).
    pub fn voxels_with_halo(&self) -> u64 {
        let layers =
            self.range.len() + usize::from(self.halo_below()) + usize::from(self.halo_above());
        let mut dims = self.dims;
        dims[self.axis.index()] = layers;
        dims.iter().map(|&n| n as u64).product()
    }

    /// Whether a card holds the slab with its halo in 32-bit positions: at most
    /// [`SLAB_VOXELS_MAX`] voxels.
    ///
    /// Errors: [`VoxelError::Capacity`] naming `card` and the slab's voxels with its halo past
    /// [`SLAB_VOXELS_MAX`].
    pub fn fits_32_bits(&self, card: usize) -> Result<(), VoxelError> {
        let voxels = self.voxels_with_halo();
        if voxels > SLAB_VOXELS_MAX {
            return Err(VoxelError::Capacity {
                what: format!("voxels of card {card}'s slab with its halo"),
                count: voxels,
                limit: SLAB_VOXELS_MAX,
                within: "a 32-bit position inside a slab holds",
            });
        }
        Ok(())
    }

    /// The position inside the slab of the voxel at the position `global` in the whole grid (its
    /// linear index, [`crate::Grid::index`]): its linear index in the slab's own voxels (`dims`,
    /// x fastest, without the halo), `None` for a voxel of no layer of the slab or a position past
    /// the grid. A slab that [`Slab::fits_32_bits`] holds every position in 32 bits.
    ///
    /// # Panics
    ///
    /// Where the slab's position passes `u32` (a slab that does not [`Slab::fits_32_bits`]).
    pub fn local(&self, global: u64) -> Option<u32> {
        let [nx, ny, nz] = self.grid.map(|n| n as u64);
        if global >= nx * ny * nz {
            return None;
        }
        let g = [global % nx, global / nx % ny, global / (nx * ny)];
        let a = self.axis.index();
        if !self.range.contains(&(g[a] as usize)) {
            return None;
        }
        let [i, j, k]: [u64; 3] = std::array::from_fn(|d| g[d] - self.origin[d] as u64);
        let [sx, sy, _] = self.dims.map(|n| n as u64);
        let local = i + sx * (j + sy * k);
        Some(u32::try_from(local).expect("a slab of 32-bit positions"))
    }

    /// The position in the whole grid of the voxel at the position `local` inside the slab, the
    /// inverse of [`Slab::local`].
    pub fn global(&self, local: u32) -> u64 {
        let [sx, sy, _] = self.dims.map(|n| n as u64);
        let local = u64::from(local);
        let l = [local % sx, local / sx % sy, local / (sx * sy)];
        let [i, j, k]: [u64; 3] = std::array::from_fn(|d| l[d] + self.origin[d] as u64);
        let [nx, ny, _] = self.grid.map(|n| n as u64);
        i + nx * (j + ny * k)
    }

    /// Whether a slab lies below this one along the axis: a halo layer below it.
    pub fn halo_below(&self) -> bool {
        self.range.start > 0
    }

    /// Whether a slab lies above this one along the axis: a halo layer above it.
    pub fn halo_above(&self) -> bool {
        self.range.end < self.grid[self.axis.index()]
    }
}

impl Partition {
    /// The partition of a grid of `dims` voxels along `axis` into `cards` slabs, each cut into
    /// `blocks` blocks, balancing the layers' `weights` (one per layer along the axis,
    /// [`layer_weights`]).
    ///
    /// The layers fall into `G = floor(n / ALIGN)` groups of [`ALIGN`] layers, the remainder of
    /// `n` joining the last; `W_g` is the weight of group `g` and `W` their sum. The cards' cuts
    /// come first: cut `k` of `cards` falls after the group `g_k` in `(g_{k-1} + blocks - 1,
    /// G - blocks (cards - k)]`, so that every slab holds a group per block, whose prefix weight
    /// `W_1 + .. + W_{g_k}` is closest to `k W / cards`, the lower of two as close. Each slab is
    /// then cut into its blocks by the same rule on its own layers (a group per block). One part
    /// takes the whole axis, whatever its length.
    ///
    /// Errors: [`VoxelError::Partition`] where `cards * blocks` exceeds `G` (more than one part,
    /// naming the axis and its voxels); [`VoxelError::Contract`] for no card or no block, or
    /// weights that are not one per layer along the axis; [`VoxelError::Capacity`] naming the
    /// first card whose slab with its halo passes [`SLAB_VOXELS_MAX`] voxels
    /// ([`Slab::fits_32_bits`]).
    pub fn new(
        dims: [usize; 3],
        axis: Axis,
        cards: usize,
        blocks: usize,
        weights: &[u64],
    ) -> Result<Partition, VoxelError> {
        let n = dims[axis.index()];
        if cards == 0 || blocks == 0 {
            return Err(VoxelError::Contract(ContractError::Invalid(format!(
                "a partition into {cards} cards of {blocks} blocks: at least one of each"
            ))));
        }
        if weights.len() != n {
            return Err(VoxelError::Contract(ContractError::Invalid(format!(
                "{} layer weights for the {n} layers along {}",
                weights.len(),
                axis.letter()
            ))));
        }
        let parts = cards * blocks;
        if parts > 1 && n / ALIGN < parts {
            return Err(VoxelError::Partition {
                axis: axis.letter(),
                voxels: n,
                parts,
            });
        }
        let slabs = cut(weights, cards, blocks);
        let mut cuts = Vec::with_capacity(parts + 1);
        for slab in slabs.windows(2) {
            let inner = cut(&weights[slab[0]..slab[1]], blocks, 1);
            cuts.extend(inner[..blocks].iter().map(|&c| slab[0] + c));
        }
        cuts.push(n);
        let partition = Partition {
            dims,
            axis,
            cards,
            blocks,
            cuts,
            trees_apart: false,
        };
        for card in 0..cards {
            partition.slab(card).fits_32_bits(card)?;
        }
        Ok(partition)
    }

    /// The partition of a grid of `dims` voxels into one part on one card, along
    /// [`DEFAULT_AXIS`].
    pub fn whole(dims: [usize; 3]) -> Partition {
        Partition {
            dims,
            axis: DEFAULT_AXIS,
            cards: 1,
            blocks: 1,
            cuts: vec![0, dims[DEFAULT_AXIS.index()]],
            trees_apart: false,
        }
    }

    /// The partition with the trees swept apart from the tissue: in each pass the nodes of the
    /// inflow trees (A and P, [`swept_before`]) are swept before every part's tissue and the
    /// nodes of the draining trees (V, and B in the bile phase) after it, each tree in its own
    /// pressure order ([`crate::transport::SweepOrder::of_tree`]), the tissue in its own
    /// ([`crate::transport::SweepOrder::of_tissue`]); the slabs and blocks of the tissue are the
    /// same. The trees are then parts of their own, of one copy each, whatever the cards: a link
    /// against the order (a ball voxel draining into an A or P node, a V node feeding a ball
    /// voxel) is read across a cut, as a tissue face between two parts is
    /// ([`passes::count_crossings`]). `Partition::whole(dims).trees_apart()` is the one-card
    /// split.
    pub fn trees_apart(self) -> Partition {
        Partition {
            trees_apart: true,
            ..self
        }
    }

    /// Whether the trees are swept apart from the tissue ([`Partition::trees_apart`]), else
    /// their nodes are swept in the chain with the tissue, a copy on every part.
    pub fn has_trees_apart(&self) -> bool {
        self.trees_apart
    }

    /// The axis of the cuts.
    pub fn axis(&self) -> Axis {
        self.axis
    }

    /// The cards, one slab each.
    pub fn cards(&self) -> usize {
        self.cards
    }

    /// The blocks of each card's slab.
    pub fn blocks(&self) -> usize {
        self.blocks
    }

    /// The parts, `cards * blocks`: part `p` is block `p % blocks` of card `p / blocks`.
    pub fn parts(&self) -> usize {
        self.cards * self.blocks
    }

    /// The layers of part `p` along the axis.
    ///
    /// # Panics
    ///
    /// Where `p` is not below [`Partition::parts`].
    pub fn part_range(&self, p: usize) -> Range<usize> {
        self.cuts[p]..self.cuts[p + 1]
    }

    /// The part of the voxel `ijk`.
    ///
    /// # Panics
    ///
    /// Where `ijk` lies outside the grid along the axis.
    pub fn part_of(&self, ijk: [usize; 3]) -> usize {
        let layer = ijk[self.axis.index()];
        assert!(
            layer < self.dims[self.axis.index()],
            "voxel {ijk:?} outside the grid"
        );
        self.cuts.partition_point(|&c| c <= layer) - 1
    }

    /// The part of each layer along the axis.
    pub(crate) fn layer_parts(&self) -> Vec<usize> {
        (0..self.parts())
            .flat_map(|p| self.part_range(p).map(move |_| p))
            .collect()
    }

    /// The slab of `card`: its blocks' layers together.
    ///
    /// # Panics
    ///
    /// Where `card` is not below [`Partition::cards`].
    pub fn slab(&self, card: usize) -> Slab {
        let a = self.axis.index();
        let range = self.cuts[card * self.blocks]..self.cuts[(card + 1) * self.blocks];
        let mut origin = [0; 3];
        origin[a] = range.start;
        let mut dims = self.dims;
        dims[a] = range.len();
        Slab {
            axis: self.axis,
            range,
            origin,
            dims,
            grid: self.dims,
        }
    }

    /// The voxels of the grid along x, y and z.
    pub fn dims(&self) -> [usize; 3] {
        self.dims
    }
}

/// The cuts of the layers of `weights` into `parts` parts of at least `least` groups of [`ALIGN`]
/// layers each (the rule of [`Partition::new`]): the first layer of each part relative to the
/// first of `weights`, and their end, `parts + 1` in all. One part takes them all.
///
/// # Panics
///
/// Where the layers hold fewer than `parts * least` groups and `parts > 1`.
fn cut(weights: &[u64], parts: usize, least: usize) -> Vec<usize> {
    let n = weights.len();
    if parts == 1 {
        return vec![0, n];
    }
    let groups = n / ALIGN;
    assert!(groups >= parts * least, "{groups} groups for {parts} parts");
    // The weight of the first `g` groups, the last group with the remainder.
    let mut prefix = vec![0u64; groups + 1];
    for (layer, &w) in weights.iter().enumerate() {
        prefix[(layer / ALIGN + 1).min(groups)] += w;
    }
    for g in 1..=groups {
        prefix[g] += prefix[g - 1];
    }
    let total = u128::from(prefix[groups]);
    let mut cuts = vec![0];
    let mut before = 0;
    for k in 1..parts {
        let target = k as u128 * total;
        let off = |g: usize| (parts as u128 * u128::from(prefix[g])).abs_diff(target);
        let range = before + least..=groups - least * (parts - k);
        // The first of the closest: `min_by_key` keeps the first of equal keys.
        let g = range.min_by_key(|&g| off(g)).expect("a group to cut after");
        cuts.push(g * ALIGN);
        before = g;
    }
    cuts.push(n);
    cuts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ten_group_axis_of_skewed_weights_keeps_a_group_per_block_in_every_slab() {
        // All the weight in the first group: the slabs still hold three groups each.
        let mut weights = vec![0u64; 160];
        weights[..16].fill(1);
        let partition = Partition::new([160, 1, 1], Axis::X, 3, 3, &weights).unwrap();
        for card in 0..3 {
            assert!(partition.slab(card).range.len() >= 3 * ALIGN, "card {card}");
        }
        for p in 0..9 {
            assert!(partition.part_range(p).len() >= ALIGN, "part {p}");
        }
    }

    #[test]
    fn one_part_takes_an_axis_shorter_than_a_group() {
        let partition = Partition::new([5, 3, 2], Axis::X, 1, 1, &[1; 5]).unwrap();
        assert_eq!(partition.part_range(0), 0..5);
        assert!(!partition.slab(0).halo_below() && !partition.slab(0).halo_above());
        assert_eq!(partition.layer_parts(), vec![0; 5]);
    }
}
