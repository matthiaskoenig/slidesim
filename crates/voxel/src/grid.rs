use crate::VoxelError;

/// A regular grid of cubic voxels over a box.
///
/// Voxel `(i, j, k)` spans `min_um + [i, i + 1) * voxel_um` along x (and alike along y and z):
/// its lower faces belong to it, its upper faces to the next voxel, so a point on the upper
/// faces of the box is outside. Its linear index runs x fastest, `i + nx (j + ny k)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grid {
    /// The lower corner of the box in um.
    pub min_um: [f64; 3],
    /// The edge of a voxel in um.
    pub voxel_um: f64,
    /// The number of voxels along x, y and z, each at least 1.
    pub dims: [usize; 3],
}

impl Grid {
    /// The grid of voxels of edge `voxel_um` over the box `bounds_um` (lower and upper corner).
    ///
    /// Errors: [`VoxelError::Grid`] for a `voxel_um` that is not finite and > 0, bounds that are
    /// no box, and an extent that is not a whole number of voxels, naming the extent and the
    /// voxel size (the rule of [`contracts::grid_dims`]; a grid is never rounded to fit).
    pub fn new(bounds_um: [[f64; 3]; 2], voxel_um: f64) -> Result<Grid, VoxelError> {
        let dims = contracts::grid_dims(bounds_um, voxel_um)
            .map_err(|e| VoxelError::Grid(e.to_string()))?;
        Ok(Grid {
            min_um: bounds_um[0],
            voxel_um,
            dims,
        })
    }

    /// The number of voxels.
    pub fn len(&self) -> usize {
        self.dims.iter().product()
    }

    /// Whether the grid has no voxel; never true for a grid of [`Grid::new`].
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The linear index of voxel `(i, j, k)`, x fastest: `i + nx (j + ny k)`.
    pub fn index(&self, [i, j, k]: [usize; 3]) -> usize {
        let [nx, ny, _] = self.dims;
        i + nx * (j + ny * k)
    }

    /// The voxel `(i, j, k)` of the linear index `index`, the inverse of [`Grid::index`].
    pub fn ijk(&self, index: usize) -> [usize; 3] {
        ijk(self.dims, index)
    }

    /// The centre of voxel `(i, j, k)` in um: `min_um + (i + 1/2) voxel_um` along x, alike along
    /// y and z.
    pub fn centre_um(&self, ijk: [usize; 3]) -> [f64; 3] {
        std::array::from_fn(|a| self.min_um[a] + (ijk[a] as f64 + 0.5) * self.voxel_um)
    }

    /// The voxel holding the point `p_um`, or `None` outside the box (on its upper faces too) or
    /// for a coordinate that is not a number.
    pub fn voxel_of(&self, p_um: [f64; 3]) -> Option<[usize; 3]> {
        let mut ijk = [0; 3];
        for a in 0..3 {
            let t = (p_um[a] - self.min_um[a]) / self.voxel_um;
            if !(t >= 0.0 && t < self.dims[a] as f64) {
                return None;
            }
            ijk[a] = t as usize;
        }
        Some(ijk)
    }

    /// The upper corner of the box in um, `min_um + dims voxel_um`.
    pub(crate) fn upper_um(&self) -> [f64; 3] {
        std::array::from_fn(|a| self.min_um[a] + self.dims[a] as f64 * self.voxel_um)
    }

    /// Whether the point `p_um` lies in the closed box, its upper faces included: where a vessel
    /// segment end or a terminal counts as in the box.
    pub(crate) fn in_closed_box(&self, p_um: [f64; 3]) -> bool {
        let upper = self.upper_um();
        (0..3).all(|a| self.min_um[a] <= p_um[a] && p_um[a] <= upper[a])
    }

    /// The volume of a voxel in um^3.
    pub fn voxel_volume_um3(&self) -> f64 {
        self.voxel_um.powi(3)
    }
}

/// The voxel `(i, j, k)` of the linear index `index` of a grid of `dims` voxels, x fastest
/// ([`Grid::ijk`]).
pub(crate) fn ijk([nx, ny, _]: [usize; 3], index: usize) -> [usize; 3] {
    [index % nx, index / nx % ny, index / (nx * ny)]
}
