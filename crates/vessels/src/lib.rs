//! The vascular trees of a liver vessel set, and the tissue domain around them.
//!
//! A vessel set is a directory with a `graphs/` subdirectory holding five Arrow IPC files: one
//! per vascular tree (`A.arrow` arterial, `P.arrow` portal, `V.arrow` hepatic vein, `B.arrow`
//! biliary) and `T.arrow`, the table of terminal units. [`VesselTrees::load`] reads them all;
//! `B.arrow` may be missing, in a set of the blood alone.
//!
//! Lengths are in millimetres throughout, as the vessel sets write them; volumes are in litres,
//! which [`VOLUME_UNIT_MM3`] converts.
//!
//! The feature `mesh` (default) adds the tissue domain for the finite element mesher
//! (`Vessels::domain`, `Vessels::bead_areas`, `bead_radius`, `TAGS` and the grading constants),
//! which needs the crate `mesher` and through it PETSc. Without it the crate is the Arrow reader
//! and the geometry of the trees (capsules, terminals, volume samples), as the voxel engine uses
//! them.

#[cfg(feature = "mesh")]
mod domain;
#[cfg(any(test, feature = "fixture"))]
pub mod fixture;
mod geometry;
mod porosity;
mod random;
mod read;

#[cfg(feature = "mesh")]
pub use domain::{CREASE_OVER_SIZE, GRADING, MAX_GRADING, TAGS, WALL_OVER_RADIUS, bead_radius};
pub use geometry::{Capsule, Segment, Terminal, UNION_SAMPLES_PER_AXIS, Vessels, radius_um};
pub use porosity::SAMPLES_PER_AXIS;
pub use read::{
    PA_PER_MMHG, RawSegment, RawTerminal, RawTree, TreeId, UM3_PER_S_PER_L_PER_MIN,
    VOLUME_UNIT_MM3, VesselError, VesselTrees,
};
