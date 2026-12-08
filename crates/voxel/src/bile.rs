//! The bile phase beside the blood: where the tissue secretes bile fluid, and the two problems
//! of a study with the bile phase, the blood's with the sink of the secreted water and the
//! bile's with its source.
//!
//! The hepatocytes secrete bile fluid into the canaliculi of every voxel of tissue from which the
//! bile can reach the biliary tree: the tissue voxels connected through open faces to a voxel of
//! the ball of a terminal of B (a link of its well). A part of the tissue that no such ball
//! reaches (tissue cut off by the lumen or the box) has no outlet for its bile: it secretes
//! nothing, its bile pressure is no unknown, and its blood loses no water.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use contracts::{Bile, Perfusion, VoxelSpec};
use rayon::prelude::*;
use vessels::VesselTrees;

use crate::perfusion::neighbours;
use crate::reduce::{Accumulator, Neumaier, grid_sum};
use crate::{PerfusionProblem, VoxelError};

/// The voxels that secrete bile ([`secreting`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Secreting {
    /// A bit per voxel of the grid, in the order of [`crate::Grid::index`] (voxel `v`'s the bit
    /// `v % 64` of the word `v / 64`), set where the voxel secretes: the voxels of the volume
    /// source of both phases ([`crate::perfusion::VolumeSource::voxels`]).
    pub voxels: Arc<[u64]>,
    /// The tissue volume in um^3 of the tissue voxels that do not secrete: the tissue that no
    /// ball of a terminal of B reaches.
    pub dry_tissue_um3: f64,
}

/// The voxels of the bile's problem `bile` ([`PerfusionProblem::assemble_bile`]) that secrete:
/// those of tissue connected through open faces (a conductance above 0) to a voxel of the ball of
/// a terminal of B, a link of its well ([`crate::Wells::for_each_link`]); and the tissue volume of
/// the other tissue voxels, a sum per brick ([`crate::reduce::grid_sum`]).
///
/// The connected voxels are found front by front from the balls' voxels, each front's voxels on
/// the threads of the rayon pool marking their neighbours in a shared bit set: the set is the
/// voxels the fronts reach, whatever order they reach them in, so the result is the same bit for
/// bit on any number of threads.
pub fn secreting(bile: &PerfusionProblem) -> Secreting {
    let grid = &bile.grid;
    let tissue = &bile.fractions.tissue;
    let bits: Vec<AtomicU64> = (0..grid.len().div_ceil(64))
        .map(|_| AtomicU64::new(0))
        .collect();
    // Whether this call set the bit of voxel `v`, which was unset.
    let mark = |v: usize| {
        let mask = 1u64 << (v % 64);
        bits[v / 64].fetch_or(mask, Ordering::Relaxed) & mask == 0
    };
    let wells = &bile.wells;
    let mut front: Vec<usize> = (0..wells.len())
        .into_par_iter()
        .flat_map_iter(|w| {
            let mut voxels = Vec::new();
            wells.for_each_link(w, tissue, |v, _| voxels.push(v));
            voxels
        })
        .filter(|&v| mark(v))
        .collect();
    while !front.is_empty() {
        front = (front.par_iter())
            .flat_map_iter(|&v| neighbours(grid, &bile.face_g, v))
            .filter(|&(w, g)| g > 0.0 && tissue[w] > 0.0 && mark(w))
            .map(|(w, _)| w)
            .collect();
    }
    let voxels: Arc<[u64]> = bits.into_iter().map(AtomicU64::into_inner).collect();
    let volume = grid.voxel_um.powi(3);
    let dry_tissue_um3 = grid_sum::<Neumaier>(grid.dims, |v| {
        let v = v as usize;
        let t = tissue[v];
        let secretes = (voxels[v / 64] >> (v % 64)) & 1 == 1;
        (t > 0.0 && !secretes).then(|| f64::from(t) * volume)
    })
    .value();
    Secreting {
        voxels,
        dry_tissue_um3,
    }
}

/// The two problems of a study with the bile phase and the voxels that secrete ([`assemble`]).
#[derive(Debug, Clone)]
pub struct Phases {
    /// The blood's problem ([`PerfusionProblem::assemble`]) with the sink of the secreted water.
    pub blood: PerfusionProblem,
    /// The bile's problem ([`PerfusionProblem::assemble_bile`]) with the secretion as its source.
    pub bile: PerfusionProblem,
    /// The voxels that secrete ([`secreting`]).
    pub secreting: Secreting,
}

/// The blood's and the bile's problems of the voxel grid `spec` and the vessel set `raw` with the
/// study's `perfusion` and `bile`, in this order: the blood's problem, the bile's beside it, the
/// voxels that secrete from the bile's, and the secretion `bile.secretion_per_s` in both
/// ([`PerfusionProblem::with_secretion`]): the bile's source, the blood's sink.
///
/// Errors: those of [`PerfusionProblem::assemble`] and [`PerfusionProblem::assemble_bile`].
pub fn assemble(
    spec: &VoxelSpec,
    perfusion: &Perfusion,
    bile: &Bile,
    raw: &VesselTrees,
) -> Result<Phases, VoxelError> {
    let blood = PerfusionProblem::assemble(spec, perfusion, raw)?;
    let problem = PerfusionProblem::assemble_bile(spec, bile, raw, &blood)?;
    let secreting = secreting(&problem);
    let rate = bile.secretion_per_s;
    Ok(Phases {
        blood: blood.with_secretion(&secreting, rate),
        bile: problem.with_secretion(&secreting, rate),
        secreting,
    })
}
