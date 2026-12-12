//! The voxel engine of voxstrata: perfusion, transport and cell models on a regular grid of cubic
//! voxels, with a CPU reference in double precision and a CUDA path.
//!
//! It runs a scene of `format: "voxels"` (`contracts::VoxelSpec`): a liver vessel set over a box
//! of voxels, each voxel tissue (sinusoidal blood and hepatocytes) less the share of it the
//! vessels' lumen fills, and the vascular trees as graphs of vessel pieces clipped to the voxels.
//! The ideal lobules of a scene of `format: "lobules"` (`contracts::LobuleSpec`) are voxelized
//! too ([`lobule::LobuleVoxels`]): their veins' voxels held at the walls' pressures and
//! concentrations, no trees.
//!
//! Units are those of the contracts: um, s, Pa, mM; flows um^3/s, amounts mM um^3.

pub mod bile;
pub mod cells;
pub mod clip;
pub mod cuda;
mod device;
mod error;
pub mod fractions;
mod graph;
mod grid;
pub mod host;
pub mod lobule;
pub mod multigrid;
pub mod observe;
pub mod partition;
pub mod perfusion;
pub mod problem;
pub mod provenance;
pub mod reduce;
pub mod run;
pub mod store;
pub mod testing;
pub mod transport;
pub mod trees;
pub mod wells;

pub use cuda::CudaDevice;
pub use device::Device;
pub use error::VoxelError;
pub use fractions::Fractions;
pub use graph::{Edge, GraphTerminal, Node, Root, VesselGraph};
pub use grid::Grid;
pub use problem::PerfusionProblem;
pub use wells::{Well, WellSizes, Wells};
