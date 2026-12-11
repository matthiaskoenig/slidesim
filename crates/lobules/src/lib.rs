//! The geometry of parametric ideal lobules, free of PETSc and of the mesher, so that a grid of
//! voxels can be cut from the same lobules the mesher meshes.
//!
//! [`Lobules`] builds the 2D lobules of a [`contracts::LobuleSpec`] (a hexagonal lattice of
//! veins, the Voronoi cells around them, circular holes at their centres and corners): their
//! tagged [`contracts::Polygons`], the relative position of a point between the two kinds of
//! holes, and the signed distances of the walls and of the outer border. [`Lobules3d`] is their
//! 3D geometry: the vessel axes as [`Curve`]s through points jittered per control height, the
//! signed distances of the tubes and of the lateral border, the size field and the relative
//! position, all in 3D distances. The crate `mesher` meshes both (`mesher::lobule_domain`,
//! `mesher::lobule_size`, `mesher::lobule_volume_domain`).
//!
//! Every step is plain Rust and iterates no hash map or set, so the same spec gives the same
//! geometry, bit for bit, on one target.

mod curve;
mod error;
mod lobules;
mod lobules3d;
mod random;
#[doc(hidden)]
pub mod testing;
pub mod vector;

pub use curve::{Curve, Nearest};
pub use error::LobuleError;
pub use lobules::Lobules;
pub use lobules3d::{Lobules3d, MAX_WALL_OVER_RADIUS};

/// A vessel of [`Lobules`] or [`Lobules3d`]: a central vein (an index of [`Lobules::veins`] or
/// [`Lobules3d::centrals`]) or a portal tract (of [`Lobules::corners`] or
/// [`Lobules3d::portals`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vessel {
    /// A central vein, by its index among the veins of the tissue.
    Central(usize),
    /// A portal tract, by its index among the corners.
    Portal(usize),
}

/// The threshold of a size field at the distance `d` from its wall: `min` up to `dist_min`,
/// linear up to `max` at `dist_max`, `max` beyond.
pub fn ramp(min: f64, max: f64, dist_min: f64, dist_max: f64, d: f64) -> f64 {
    if d <= dist_min {
        min
    } else if d >= dist_max {
        max
    } else {
        min + (max - min) * (d - dist_min) / (dist_max - dist_min)
    }
}
