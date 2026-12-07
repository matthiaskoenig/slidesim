//! The regions of a run's curves ([`Regions`]): the whole grid `all`, then the study's boxes, each
//! as the box of voxel indices whose centres it holds.

use std::ops::Range;

use contracts::VoxelRegion;

use crate::Grid;

/// The regions of a grid: `all` first, then the study's `voxel.regions` in their order, each the
/// voxels whose centre lies in its box `[min_um, max_um)` on every axis, a range of indices per
/// axis (the centres increase along each).
#[derive(Debug, Clone, PartialEq)]
pub struct Regions {
    /// The ids, `all` first.
    ids: Vec<String>,
    /// The voxel indices of each region along x, y and z.
    boxes: Vec<[Range<usize>; 3]>,
}

impl Regions {
    /// The regions of `grid`: `all`, the whole grid, then each of `regions`. A box that holds no
    /// voxel centre on an axis (which [`contracts::check_voxels`] refuses) is empty.
    pub fn new(grid: &Grid, regions: &[VoxelRegion]) -> Regions {
        let mut ids = vec!["all".to_string()];
        let mut boxes = vec![grid.dims.map(|n| 0..n)];
        for region in regions {
            ids.push(region.id.clone());
            boxes.push(std::array::from_fn(|a| {
                let centre = |i: usize| grid.min_um[a] + (i as f64 + 0.5) * grid.voxel_um;
                let n = grid.dims[a];
                let first = (0..n).find(|&i| centre(i) >= region.min_um[a]).unwrap_or(n);
                let end = (first..n)
                    .find(|&i| centre(i) >= region.max_um[a])
                    .unwrap_or(n);
                first..end
            }));
        }
        Regions { ids, boxes }
    }

    /// The ids of the regions, `all` first.
    pub fn ids(&self) -> &[String] {
        &self.ids
    }

    /// The number of regions, `all` among them.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether there are no regions: never, `all` is one.
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// The voxel indices of the region `r` along x, y and z.
    pub fn index_box(&self, r: usize) -> &[Range<usize>; 3] {
        &self.boxes[r]
    }

    /// Whether the voxel `ijk` lies in the region `r`.
    pub fn contains(&self, r: usize, ijk: [usize; 3]) -> bool {
        (0..3).all(|a| self.boxes[r][a].contains(&ijk[a]))
    }

    /// Whether the region `r` holds a voxel of the block of voxels from `lo` to `hi` (exclusive)
    /// on each axis.
    pub(crate) fn meets(&self, r: usize, lo: [usize; 3], hi: [usize; 3]) -> bool {
        (0..3).all(|a| self.boxes[r][a].start < hi[a] && lo[a] < self.boxes[r][a].end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_region_holds_the_voxels_whose_centres_lie_in_its_box() {
        let grid = Grid::new([[0.0; 3], [1000.0, 500.0, 300.0]], 100.0).unwrap();
        let region = VoxelRegion {
            id: "r".into(),
            // Centres at 50, 150, .. : x from 150 (on the lower face, in) to 450 (on the upper
            // face, out); y over the box and past it; z the centre 250 alone.
            min_um: [150.0, -1000.0, 200.0],
            max_um: [450.0, 1000.0, 260.0],
        };
        let regions = Regions::new(&grid, &[region]);
        assert_eq!(regions.ids(), ["all", "r"]);
        assert_eq!(regions.index_box(0), &[0..10, 0..5, 0..3]);
        assert_eq!(regions.index_box(1), &[1..4, 0..5, 2..3]);
        assert!(regions.contains(1, [3, 4, 2]) && !regions.contains(1, [4, 4, 2]));
        assert!(regions.meets(1, [0, 0, 0], [2, 2, 3]) && !regions.meets(1, [4, 0, 0], [8, 2, 3]));
    }
}
