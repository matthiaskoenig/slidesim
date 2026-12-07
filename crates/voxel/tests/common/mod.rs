//! Helpers of the perfusion tests on the CPU and on CUDA: the constants of the set 10 study, the
//! problems built by hand and a vessel set entering its box three times.

#![allow(dead_code)]

use voxel::{Fractions, Grid, PerfusionProblem, VesselGraph};

pub mod balls;
pub mod cells;
pub mod entries;
pub mod observe;
pub mod reference;
pub mod studies;
pub mod sweep;
pub mod transport;

/// A well of a problem with its links found ([`voxel::Wells::links`]): its terminal, its node,
/// its voxels in their order and their conductances.
#[derive(Debug, Clone, PartialEq)]
pub struct WellLinks {
    /// The terminal.
    pub terminal: u32,
    /// The terminal's node.
    pub node: u32,
    /// The voxels of its links, ascending.
    pub voxels: Vec<u32>,
    /// The conductance of each link.
    pub g: Vec<f64>,
}

/// The wells of `problem` with their links found, in their order.
pub fn wells_of(problem: &PerfusionProblem) -> Vec<WellLinks> {
    (problem.wells.wells().iter().enumerate())
        .map(|(w, well)| {
            let (voxels, g) = problem.wells.links(w, &problem.fractions.tissue);
            WellLinks {
                terminal: well.terminal,
                node: well.node,
                voxels,
                g,
            }
        })
        .collect()
}

/// The viscosity of blood in Pa s, as the set 10 study.
pub const MU: f64 = 0.0024;

/// The tissue's hydraulic conductivity `K / mu` in um^2/(Pa s), the permeability 107.4 um^2 of
/// the set 10 study.
pub const SIGMA: f64 = 107.4 / MU;

/// A box of `dims` voxels of `voxel_um` of tissue alone, of the conductivity `SIGMA`, with the
/// voxels of `x = 0` held at `p_low` (tag 1) and those of the last `x` at `p_high` (tag 3): a
/// Darcy problem with two Dirichlet faces.
pub fn box_with_bead_faces(
    dims: [usize; 3],
    voxel_um: f64,
    p_low: f64,
    p_high: f64,
) -> PerfusionProblem {
    let upper = std::array::from_fn(|a| dims[a] as f64 * voxel_um);
    let grid = Grid::new([[0.0; 3], upper], voxel_um).unwrap();
    let g = SIGMA * voxel_um;
    let face_g = std::array::from_fn(|d| {
        (0..grid.len())
            .map(|i| if grid.ijk(i)[d] + 1 < dims[d] { g } else { 0.0 })
            .collect()
    });
    let bead_tag = (0..grid.len())
        .map(|i| match grid.ijk(i)[0] {
            0 => 1,
            x if x + 1 == dims[0] => 3,
            _ => 0,
        })
        .collect();
    PerfusionProblem {
        grid,
        face_g,
        bead_pa: [f64::NAN, p_low, f64::NAN, p_high],
        bead_tag,
        wells: Default::default(),
        graph: empty_graph(),
        root_pa: Vec::new(),
        fractions: Fractions::new(&grid, &[], false),
    }
}

/// A vessel graph without nodes.
pub fn empty_graph() -> VesselGraph {
    VesselGraph {
        nodes: Vec::new(),
        edges: Vec::new(),
        roots: Vec::new(),
        terminals: Vec::new(),
    }
}

/// A beads problem on a grid of `2^11` voxels per axis, `2^33` in all, past the 32-bit indices of
/// a solve, with no per-voxel array: what a solve must refuse before it allocates anything.
pub fn beads_past_32_bit_indices() -> PerfusionProblem {
    let grid = Grid::new([[0.0; 3], [2048.0; 3]], 1.0).unwrap();
    PerfusionProblem {
        grid,
        face_g: [Vec::new(), Vec::new(), Vec::new()],
        bead_pa: [f64::NAN, 1000.0, f64::NAN, 500.0],
        bead_tag: vec![1],
        wells: Default::default(),
        graph: empty_graph(),
        root_pa: Vec::new(),
        fractions: Fractions {
            lumen: Vec::new(),
            tissue: Vec::new().into(),
        },
    }
}
