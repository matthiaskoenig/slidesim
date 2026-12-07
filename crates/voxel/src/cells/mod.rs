//! The cells of a voxel run: in every tissue voxel one instance of the study's cell model,
//! coupled to the voxel's blood by Strang splitting, each integrated by the Rosenbrock method
//! Rodas3 of sbmlsim-core's CUDA target, on the device per voxel and on the host as the CPU
//! reference.

pub mod model;

pub use model::{CELL_MAX_STEPS, CellCompartment, CellInitial, CellModel};
