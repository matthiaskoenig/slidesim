//! The vascular trees of a liver vessel set, and the tissue domain around them.
//!
//! A vessel set is a directory with a `graphs/` subdirectory holding five Arrow IPC files: one
//! per vascular tree (`A.arrow` arterial, `P.arrow` portal, `V.arrow` hepatic vein, `B.arrow`
//! biliary) and `T.arrow`, the table of terminal units. [`VesselTrees::load`] reads all five.
//!
//! Lengths are in millimetres throughout, as the vessel sets write them; volumes are in litres,
//! which [`VOLUME_UNIT_MM3`] converts.

mod domain;
#[cfg(any(test, feature = "fixture"))]
pub mod fixture;
mod geometry;
mod porosity;
mod random;
mod read;

pub use domain::{CREASE_OVER_SIZE, GRADING, MAX_GRADING, TAGS, WALL_OVER_RADIUS, bead_radius};
pub use geometry::{Capsule, Segment, Terminal, UNION_SAMPLES_PER_AXIS, Vessels, radius_um};
pub use porosity::SAMPLES_PER_AXIS;
pub use read::{
    PA_PER_MMHG, RawSegment, RawTerminal, RawTree, TreeId, UM3_PER_S_PER_L_PER_MIN,
    VOLUME_UNIT_MM3, VesselError, VesselTrees,
};
