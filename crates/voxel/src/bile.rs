//! The bile phase beside the blood: where the tissue secretes bile fluid, and the two problems
//! of a study with the bile phase, the blood's with the sink of the secreted water and the
//! bile's with its source.
//!
//! The hepatocytes secrete bile fluid into the canaliculi of every voxel of tissue from which the
//! bile can reach the biliary tree and to which the blood brings the water: the tissue voxels
//! connected through the bile's open faces to a voxel of the ball of a terminal of B (a link of
//! its well), and through the blood's open faces to a voxel of the ball of a terminal of A, P or
//! V. A part of the tissue that misses either (tissue cut off by the lumen or the box) secretes
//! nothing: its bile has no outlet or its blood no inlet, so a source there would leave a block of
//! one of the two problems without a solution. It is dry in both: its bile pressure is no unknown
//! but at the balls of B, and its blood loses no water.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use contracts::{Bile, ContractError, Perfusion, VoxelSpec};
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
    /// The tissue volume in um^3 of the tissue voxels that do not secrete: the tissue that does
    /// not reach both a ball of a terminal of B and one of A, P or V.
    pub dry_tissue_um3: f64,
}

/// The voxels that secrete of the blood's problem `blood` ([`PerfusionProblem::assemble`]) and
/// the bile's `bile` beside it ([`PerfusionProblem::assemble_bile`]): the largest set of tissue
/// voxels each of which reaches a voxel of the ball of a terminal of `bile` (a link of its well,
/// [`crate::Wells::for_each_link`]) through `bile`'s open faces (a conductance above 0) and one of
/// a terminal of `blood` through `blood`'s, both within the set; and the tissue volume of the
/// other tissue voxels, a sum per brick ([`crate::reduce::grid_sum`]). Each voxel of the set is so
/// an unknown of both problems, through a face or a well: the bile's source and the blood's sink
/// have a solution.
///
/// The set is that of the voxels reached in both problems from their balls within the set before,
/// starting from every tissue voxel, until it is the same: the two problems' faces are open
/// between the same voxels of tissue (their tissue fractions are the same), so that the first
/// round gives the set (the components of the tissue that hold balls of both) and the second
/// confirms it. In each problem the reached voxels are found front by front from the balls'
/// voxels, each front's voxels on the threads of the rayon pool marking their neighbours in a
/// shared bit set: the set is the voxels the fronts reach, whatever order they reach them in, so
/// the result is the same bit for bit on any number of threads.
pub fn secreting(blood: &PerfusionProblem, bile: &PerfusionProblem) -> Secreting {
    let grid = &bile.grid;
    let fractions = &bile.fractions;
    assert_eq!(blood.grid, bile.grid, "the blood's and the bile's grids");
    let mut within: Vec<u64> = vec![u64::MAX; grid.len().div_ceil(64)];
    loop {
        let of_bile = reached(bile, &within);
        let of_blood = reached(blood, &within);
        let both: Vec<u64> = (of_bile.iter().zip(&of_blood))
            .map(|(a, b)| a & b)
            .collect();
        if both == within {
            break;
        }
        within = both;
    }
    let voxels: Arc<[u64]> = within.into();
    let volume = grid.voxel_um.powi(3);
    let dry_tissue_um3 = grid_sum::<Neumaier>(grid.dims, |v| {
        let v = v as usize;
        let t = fractions.tissue(v);
        (t > 0.0 && !bit(&voxels, v)).then(|| f64::from(t) * volume)
    })
    .value();
    Secreting {
        voxels,
        dry_tissue_um3,
    }
}

/// Whether the bit of voxel `v` is set in `bits` (a bit per voxel, `v % 64` of word `v / 64`).
fn bit(bits: &[u64], v: usize) -> bool {
    (bits[v / 64] >> (v % 64)) & 1 == 1
}

/// The tissue voxels of `problem` with their bit in `within` that reach a link of one of its
/// wells through its open faces between such voxels, a bit per voxel; front by front on the
/// threads of the rayon pool ([`secreting`]).
fn reached(problem: &PerfusionProblem, within: &[u64]) -> Vec<u64> {
    let grid = &problem.grid;
    let fractions = &problem.fractions;
    let bits: Vec<AtomicU64> = (0..within.len()).map(|_| AtomicU64::new(0)).collect();
    // Whether this call set the bit of voxel `v`, a tissue voxel of `within` whose bit was unset.
    let mark = |v: usize| {
        let mask = 1u64 << (v % 64);
        fractions.tissue(v) > 0.0
            && bit(within, v)
            && bits[v / 64].fetch_or(mask, Ordering::Relaxed) & mask == 0
    };
    let wells = &problem.wells;
    let mut front: Vec<usize> = (0..wells.len())
        .into_par_iter()
        .flat_map_iter(|w| {
            let mut voxels = Vec::new();
            wells.for_each_link(w, fractions, |v, _| voxels.push(v));
            voxels
        })
        .filter(|&v| mark(v))
        .collect();
    while !front.is_empty() {
        front = (front.par_iter())
            .flat_map_iter(|&v| neighbours(grid, &problem.face_g, v))
            .filter(|&(w, g)| g > 0.0 && mark(w))
            .map(|(w, _)| w)
            .collect();
    }
    bits.into_iter().map(AtomicU64::into_inner).collect()
}

/// Checks that some voxel of `secreting` secretes.
///
/// Errors: [`VoxelError::Contract`] where none does, naming B and the other trees.
pub(crate) fn check_secreting(secreting: &Secreting) -> Result<(), VoxelError> {
    if secreting.voxels.iter().all(|&word| word == 0) {
        return Err(VoxelError::Contract(ContractError::Invalid(
            "bile: no tissue voxel reaches both a ball of a terminal of B and a ball of a \
             terminal of A, P or V: nothing can secrete"
                .into(),
        )));
    }
    Ok(())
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
/// study's `perfusion` and `bile`: the blood's problem ([`PerfusionProblem::assemble`]) and
/// [`beside`] it the bile's.
///
/// Errors: those of [`PerfusionProblem::assemble`] and [`beside`].
pub fn assemble(
    spec: &VoxelSpec,
    perfusion: &Perfusion,
    bile: &Bile,
    raw: &VesselTrees,
) -> Result<Phases, VoxelError> {
    beside(
        spec,
        bile,
        raw,
        PerfusionProblem::assemble(spec, perfusion, raw)?,
    )
}

/// The two problems of a study with the bile phase from the blood's problem `blood` of the voxel
/// grid `spec` and the vessel set `raw` and the study's `bile`, in this order: the bile's problem
/// beside the blood's ([`PerfusionProblem::assemble_bile`], sharing its fractions), the voxels
/// that secrete from both ([`secreting`]), and the secretion `bile.secretion_per_s` in both
/// ([`PerfusionProblem::with_secretion`]): the bile's source, the blood's sink.
///
/// Errors: those of [`PerfusionProblem::assemble_bile`]; [`VoxelError::Contract`] where no
/// voxel secretes, no tissue voxel reaching both a ball of a terminal of B and one of A, P or V.
pub fn beside(
    spec: &VoxelSpec,
    bile: &Bile,
    raw: &VesselTrees,
    blood: PerfusionProblem,
) -> Result<Phases, VoxelError> {
    let problem = PerfusionProblem::assemble_bile(spec, bile, raw, &blood)?;
    let secreting = secreting(&blood, &problem);
    check_secreting(&secreting)?;
    let rate = bile.secretion_per_s;
    Ok(Phases {
        blood: blood.with_secretion(&secreting, rate),
        bile: problem.with_secretion(&secreting, rate),
        secreting,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{Secreting, check_secreting};

    #[test]
    fn a_study_where_nothing_secretes_is_refused() {
        let none = Secreting {
            voxels: Arc::from(vec![0u64; 3]),
            dry_tissue_um3: 5.0,
        };
        assert_eq!(
            check_secreting(&none).unwrap_err().to_string(),
            "bile: no tissue voxel reaches both a ball of a terminal of B and a ball of a \
             terminal of A, P or V: nothing can secrete"
        );
        let one = Secreting {
            voxels: Arc::from(vec![0, 1u64 << 63, 0]),
            ..none
        };
        check_secreting(&one).unwrap();
    }
}
