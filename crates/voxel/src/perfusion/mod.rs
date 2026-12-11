//! The steady perfusion solve: the pressure in the tissue's voxels (Darcy) and in the trees'
//! nodes (Poiseuille), and the flows they drive.
//!
//! The unknowns are the pressures of the free tissue voxels and of every node of the graph. The
//! held voxels (the beads, a lobule's veins) and the roots of the trees are Dirichlet points,
//! eliminated into the right-hand side; a voxel without any conductance (no tissue, every face
//! closed) is no unknown and has no pressure. A volume source of the tissue ([`VolumeSource`], the
//! bile's secretion and the blood's loss of its water) is a flow into each voxel that is an
//! unknown, in the right-hand side, and a flow into the domain in its balance. The system is
//! symmetric positive definite and solved by a preconditioned conjugate gradient in double
//! precision whose preconditioner is a symmetric block Gauss-Seidel sweep over the two blocks: the
//! exact tree solve ([`tree::TreeSolver`]) with the tissue held, a multigrid V-cycle on the tissue
//! ([`crate::multigrid::Multigrid`]) with the nodes held, and the tree solve again.

pub(crate) mod balance;
pub(crate) mod cpu;
pub(crate) mod cuda;

pub use cpu::{velocities, velocity};
pub use cuda::DevicePerfusion;
pub mod tree;

use std::ops::Range;

use std::sync::Arc;

use rayon::prelude::*;

use contracts::{Precision, VoxelWellLinks};

use crate::{CudaDevice, Device, PerfusionProblem, VoxelError};

/// The steady pressures and flows of a perfusion problem. Pressures in Pa, flows in um^3/s.
#[derive(Debug, Clone, PartialEq)]
pub struct PerfusionSolution {
    /// The pressure of each voxel in the order of [`crate::Grid::index`]: a free voxel's from the
    /// solve, a held voxel's its boundary's ([`PerfusionProblem::held`]), and NaN for a voxel
    /// that is no unknown (without tissue, or with every face closed and no well). Shared with the
    /// transport plans of the trees mode, whose well links' flows read it.
    pub tissue_pa: Arc<[f64]>,
    /// The pressure of each node of [`PerfusionProblem::graph`].
    pub node_pa: Vec<f64>,
    /// The flow through the face between each voxel and its neighbour along `+x`, `+y` and `+z`
    /// (`face_flux[d]` along axis `d`), positive towards `+d`: the face's conductance times the
    /// pressure drop, 0 on a closed face.
    pub face_flux: [Vec<f64>; 3],
    /// The flow along each edge of the graph, positive from its node `a` (towards the root) to
    /// its node `b`.
    pub edge_flow: Vec<f64>,
    /// The flow out of the held voxels of each tag into the voxels around them, at index `tag -
    /// 1` (of [`PerfusionProblem::held`]): of the beads' arterial, portal and venous tags, or of
    /// a lobule's portal and central veins; empty in the trees mode, which holds no voxel.
    pub held_flow: Vec<f64>,
    /// The flow from each root's Dirichlet point into its node, in the order of
    /// [`crate::VesselGraph::roots`].
    pub root_flow: Vec<f64>,
    /// The flow from each terminal's node into the tissue, the sum of its well's flows in the
    /// order of the well's voxels, in the order of [`crate::VesselGraph::terminals`]. The flow of
    /// a link, from the node into a voxel, is its conductance times the pressure drop
    /// ([`PerfusionSolution::well_flows`]).
    pub terminal_flow: Vec<f64>,
    /// The conjugate gradient's iterations.
    pub iterations: u32,
    /// The relative residual `|b - A x| / |b|` of the solution, recomputed from it.
    pub residual: f64,
    /// `|inflow - outflow| / inflow` over the roots, the held voxels and the volume source (its
    /// total over the voxels that are unknowns), the flows into the domain positive and those out
    /// of it negative; 0 where nothing flows.
    pub imbalance: f64,
    /// The tolerance the imbalance was held to ([`Tolerances`]): `max(imbalance,
    /// rounding * eps * S / inflow)` with `S = sum_i (|A| |x| + |b|)_i` over the unknowns at the
    /// solution and `eps` the double precision's machine epsilon. [`solve`] states `rtol` for
    /// `imbalance` and 1 for `rounding` ([`Tolerances::new`]), [`solve_with`] the fields of its
    /// [`Tolerances`]. It is the stated `imbalance` where nothing flows in or the solve took no
    /// iteration.
    pub imbalance_tolerance: f64,
    /// The volume source the flows balance ([`VolumeSource::at`]), the problem's
    /// ([`PerfusionProblem::volume_source`]): a voxel's out-flows exceed its in-flows by its
    /// source, to the solve's residual. `None` where the flows conserve volume.
    pub volume_source: Option<VolumeSource>,
    /// How a solve on a CUDA device came by the voxels' well links of the trees mode: from their
    /// compact table, or walking the bins of the wells' balls at each use, by the rule of the
    /// run ([`crate::cuda::memory::well_links_way`]); `None` on the CPU and without well links
    /// (the beads mode).
    pub well_links: Option<VoxelWellLinks>,
}

/// A volume source of the tissue: the volume of agent-free water each voxel's tissue adds to a
/// phase (the bile's secretion) or takes from it (the blood's loss of the same water), in
/// proportion to the voxel's tissue. A transport through flows that carry it dilutes the agent
/// where water is added and concentrates it where water is taken, the agent staying behind.
#[derive(Debug, Clone, PartialEq)]
pub struct VolumeSource {
    /// The volume added per s and um^3 of tissue in 1/s: positive adds volume (the bile),
    /// negative removes it (the blood's sink).
    pub rate_per_s: f64,
    /// The voxels with the source, a bit per voxel in the order of [`crate::Grid::index`] (the
    /// voxel `v`'s the bit `v % 64` of the word `v / 64`); `None` for every tissue voxel.
    pub voxels: Option<Arc<[u64]>>,
}

impl VolumeSource {
    /// The volume in um^3/s the voxel `v` of the tissue fraction `tissue` and the volume
    /// `volume_um3` adds (negative where it removes): `rate_per_s * tissue * volume_um3` where
    /// the voxel's bit is set ([`VolumeSource::voxels`]), else 0.
    pub fn at(&self, v: usize, tissue: f32, volume_um3: f64) -> f64 {
        let on = (self.voxels.as_ref())
            .is_none_or(|bits| bits.get(v / 64).is_some_and(|w| (w >> (v % 64)) & 1 == 1));
        if on {
            self.rate_per_s * f64::from(tissue) * volume_um3
        } else {
            0.0
        }
    }
}

impl PerfusionSolution {
    /// The flows of the well `w` of `problem` (the problem solved), from its node into each of its
    /// voxels: the voxels in their order (their positions in the whole grid) and the flows
    /// `g (p_node - p_voxel)` of their links ([`crate::Wells::for_each_link`]).
    pub fn well_flows(&self, problem: &PerfusionProblem, w: usize) -> (Vec<u64>, Vec<f64>) {
        let p = self.node_pa[problem.wells.wells()[w].node as usize];
        let (mut voxels, mut flows) = (Vec::new(), Vec::new());
        let tissue = &problem.fractions;
        problem.wells.for_each_link(w, tissue, |v, g| {
            voxels.push(v as u64);
            flows.push(g * (p - self.tissue_pa[v]));
        });
        (voxels, flows)
    }
}

/// The tolerances of a perfusion solve ([`solve_with`]).
///
/// The imbalance cannot fall below the rounding of the residual `b - A x` it is the sum of: the
/// residual of each unknown is computed from magnitudes of `(|A| |x| + |b|)_i`, and the
/// conjugate gradient cannot resolve the sum of the residuals below `eps` times their sum `S`
/// over the inflow (measured on set 10 beads: the imbalance stops at 0.155 of it at 3e6, 2.5e7
/// and 2e8 voxels, a floor that grows as about `N^0.62`). The imbalance's tolerance is therefore
/// `max(imbalance, rounding * eps * S / inflow)`, at least the stated one and above the
/// floor. A floor above [`IMBALANCE_CEILING`] fails the solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tolerances {
    /// The relative residual `|b - A x| / |b|` at most.
    pub residual: f64,
    /// The imbalance at most, where the rounding floor is below it.
    pub imbalance: f64,
    /// The factor of the rounding floor `eps * S / inflow` in the imbalance's tolerance, `>= 0`
    /// (1 by default; 0 holds the imbalance to `imbalance` alone).
    pub rounding: f64,
}

impl Tolerances {
    /// The tolerances of [`solve`]: `rtol` for the residual and the imbalance, the rounding
    /// floor at a factor of 1.
    pub fn new(rtol: f64) -> Tolerances {
        Tolerances {
            residual: rtol,
            imbalance: rtol,
            rounding: 1.0,
        }
    }

    /// The imbalance's tolerance for the inflow `inflow` and the magnitudes `magnitude` (`S`):
    /// `max(imbalance, rounding * eps * S / inflow)`, `imbalance` where nothing flows in.
    ///
    /// Errors: [`VoxelError::ImbalanceFloor`] where the rounding floor `eps * S / inflow`
    /// exceeds [`IMBALANCE_CEILING`] (whatever `rounding`): the inflow is too small relative to
    /// the pressures' magnitudes for the flows to balance to any useful tolerance.
    pub(crate) fn imbalance_for(&self, inflow: f64, magnitude: f64) -> Result<f64, VoxelError> {
        let floor = if inflow > 0.0 {
            f64::EPSILON * magnitude / inflow
        } else {
            return Ok(self.imbalance);
        };
        if floor > IMBALANCE_CEILING {
            return Err(VoxelError::ImbalanceFloor {
                floor,
                ceiling: IMBALANCE_CEILING,
                inflow,
                magnitude,
            });
        }
        Ok(self.imbalance.max(self.rounding * floor))
    }
}

/// The rounding floor `eps * S / inflow` of the imbalance above which a solve fails
/// ([`Tolerances`]): there the imbalance's tolerance would no longer check the flows' balance.
/// The floor of a study grows with a common offset of its pressures, which raises `S` and leaves
/// the inflow; set 10 at 100 um has 4.9e-10.
pub const IMBALANCE_CEILING: f64 = 1e-6;

/// The steady perfusion of `problem` on `device`, converged when the relative residual of the
/// pressure system is at most `rtol` (1e-10 in the design) and the imbalance of the flows
/// ([`PerfusionSolution::imbalance`]) at most `rtol` or its rounding floor, whichever is larger
/// ([`Tolerances::new`]).
///
/// The CPU ([`Device::Cpu`]) runs in double precision whatever `precision` asks (it is the
/// reference), on a rayon pool of its threads, and its solution is the same bit for bit on any
/// number of them.
///
/// Errors: [`VoxelError::Contract`] for a CPU of 0 threads or an `rtol` that is not finite and
/// positive; on a CUDA device [`VoxelError::Capacity`] naming card 0 for a grid (the one card's
/// slab) past the 32-bit positions inside a slab ([`crate::partition::SLAB_VOXELS_MAX`]), before
/// the solve allocates; [`VoxelError::Topology`] for a graph that is no forest or
/// a part of it that neither a root nor a well holds ([`tree::TreeSolver::new`]);
/// [`VoxelError::Solver`] where
/// the conjugate gradient does not converge within its iterations, naming the residual and the
/// imbalance reached; [`VoxelError::Imbalance`] where the imbalance stops falling above its
/// tolerance after the residual's convergence;
/// [`VoxelError::ImbalanceFloor`] where the imbalance's rounding floor exceeds
/// [`IMBALANCE_CEILING`].
pub fn solve(
    problem: &PerfusionProblem,
    device: &Device,
    precision: Precision,
    rtol: f64,
) -> Result<PerfusionSolution, VoxelError> {
    solve_with(problem, device, precision, &Tolerances::new(rtol))
}

/// [`solve`] to the tolerances `tolerances`.
///
/// Errors: those of [`solve`], [`VoxelError::Contract`] for a residual or imbalance tolerance
/// that is not finite and positive and for a rounding factor that is not finite and `>= 0`.
pub fn solve_with(
    problem: &PerfusionProblem,
    device: &Device,
    precision: Precision,
    tolerances: &Tolerances,
) -> Result<PerfusionSolution, VoxelError> {
    check_tolerances(tolerances)?;
    match device {
        // The CPU reference is double precision whatever is asked.
        Device::Cpu { .. } => device.run(|| cpu::solve(problem, tolerances))?,
        Device::Cuda(gpu) => {
            let mut solution =
                cuda::solve(problem, gpu, device.precision_used(precision), tolerances)?;
            solution.face_flux = cpu::face_fluxes(problem, &solution.tissue_pa);
            Ok(solution)
        }
    }
}

/// The checks of `tolerances` before a solve ([`solve_with`], [`solve_on_device`]).
///
/// Errors: [`VoxelError::Contract`] for a residual or imbalance tolerance that is not finite and
/// positive and for a rounding factor that is not finite and `>= 0`.
fn check_tolerances(tolerances: &Tolerances) -> Result<(), VoxelError> {
    let invalid =
        |message: String| VoxelError::Contract(contracts::ContractError::Invalid(message));
    for (what, value) in [
        ("relative tolerance", tolerances.residual),
        ("imbalance tolerance", tolerances.imbalance),
    ] {
        if !(value.is_finite() && value > 0.0) {
            return Err(invalid(format!(
                "the perfusion's {what} must be finite and > 0, got {value}"
            )));
        }
    }
    let rounding = tolerances.rounding;
    if !(rounding.is_finite() && rounding >= 0.0) {
        return Err(invalid(format!(
            "the factor of the perfusion's rounding floor must be finite and >= 0, got {rounding}"
        )));
    }
    Ok(())
}

/// The steady perfusion of `problem` on the CUDA device `device` in `precision` ([`solve`]),
/// converged as [`solve`] is to `rtol`, and on the device the arrays the transport's plan is
/// built from there ([`DevicePerfusion`], [`crate::transport::DeviceFlows::build`]). The solve
/// keeps its voxels' pressures on the device (the host's, with the held voxels at their boundaries'
/// pressures and NaN where no unknown) and the problem's face conductances its operator held, 32
/// bytes per voxel in double, and frees its other buffers. Its wells' links come by as a run's
/// ([`crate::cuda::wells::WellLinks::Fit`]): from their compact table where the solve with it
/// leaves a tenth of the card free, else walking the bins. The solution comes without its faces'
/// flows ([`PerfusionSolution::face_flux`] empty), which the device computes, and with every
/// other field.
///
/// Errors: those of [`solve_with`] and of [`DevicePerfusion::upload`].
pub fn solve_on_device(
    problem: &PerfusionProblem,
    device: &CudaDevice,
    precision: Precision,
    rtol: f64,
) -> Result<(PerfusionSolution, DevicePerfusion), VoxelError> {
    let tolerances = Tolerances::new(rtol);
    check_tolerances(&tolerances)?;
    cuda::solve_on_device(
        problem,
        device,
        precision,
        &tolerances,
        crate::cuda::wells::WellLinks::Fit,
    )
}

/// The entries a deterministic sum adds up one after the other; the sums of the blocks are added
/// in their order, so the result does not depend on the threads.
pub(crate) const BLOCK: usize = 4096;

/// The sum over `0..n` of `f` of each block of [`BLOCK`] indices, the blocks on the threads of
/// the rayon pool and their sums added in their order.
pub(crate) fn sum_blocks(n: usize, f: impl Fn(Range<usize>) -> f64 + Sync) -> f64 {
    let sums: Vec<f64> = (0..n.div_ceil(BLOCK))
        .into_par_iter()
        .map(|b| f(b * BLOCK..n.min((b + 1) * BLOCK)))
        .collect();
    sums.iter().sum()
}

/// The coefficients of the tissue block of the pressure system, a value per voxel.
#[derive(Debug, Clone)]
pub(crate) struct Tissue {
    /// The diagonal: the conductances of the voxel's six faces plus those of its wells; 0 for a
    /// voxel that is no unknown (a held voxel, or a voxel without any conductance).
    pub diag: Vec<f64>,
    /// The part of `diag` from the faces to held voxels, whose far side is held. Only the
    /// multigrid's build reads it: the solve empties it after.
    pub held: Vec<f64>,
    /// The part of `diag` from the wells: the sum of the conductances of the wells reaching the
    /// voxel; empty where the problem has no wells, and after the multigrid's build, like
    /// `held`.
    pub well: Vec<f64>,
    /// The flow the held voxels drive into the voxel with the free voxels at 0, each face to a
    /// held voxel's conductance times its boundary's pressure, and the volume source of a voxel
    /// that is an unknown ([`VolumeSource::at`]).
    pub rhs: Vec<f64>,
    /// The volume source's flow into the domain in um^3/s: its sum over the voxels that are not
    /// held, per brick ([`PerfusionProblem::volume_source_total`]), every one of which is an
    /// unknown (checked as the block is built); 0 without a source.
    pub source: f64,
}

impl Tissue {
    /// The tissue block of `problem`, with `well` the sum of the well conductances of each voxel
    /// (empty for none), one layer of voxels at a time on the threads of the rayon pool.
    pub(crate) fn new(problem: &PerfusionProblem, well: Vec<f64>) -> Tissue {
        let grid = &problem.grid;
        let [nx, ny, _] = grid.dims;
        let layer = nx * ny;
        let n = grid.len();
        let mut diag = vec![0.0; n];
        let mut held = vec![0.0; n];
        let mut rhs = vec![0.0; n];
        (
            diag.par_chunks_mut(layer),
            held.par_chunks_mut(layer),
            rhs.par_chunks_mut(layer),
        )
            .into_par_iter()
            .enumerate()
            .for_each(|(k, (diag, held_out, rhs))| {
                for n in 0..diag.len() {
                    if let Some(row) = Row::of(problem, &well, n + layer * k) {
                        (diag[n], held_out[n], rhs[n]) = (row.diag, row.terms.held, row.rhs);
                    }
                }
            });
        let source = problem.volume_source_total();
        Tissue {
            diag,
            held,
            well,
            rhs,
            source,
        }
    }

    /// The operator of the tissue block of `problem` for its multigrid
    /// ([`crate::multigrid::Multigrid::of_operator`]): the voxels of a positive diagonal the
    /// unknowns, the problem's face conductances between them, the faces to held voxels held and
    /// the wells as volume terms.
    pub(crate) fn operator(&self, problem: &PerfusionProblem) -> crate::multigrid::Operator {
        crate::multigrid::Operator {
            dims: problem.grid.dims,
            face: problem.face_g.clone(),
            held: self.held.clone(),
            volume: self.well.clone(),
            unknown: self.diag.par_iter().map(|&d| d > 0.0).collect(),
        }
    }
}

/// The right-hand side of the tissue block of `problem` alone, [`Tissue::rhs`] with its bits,
/// `well` the sum of the well conductances of each voxel (empty for none), one layer of voxels at
/// a time on the threads of the rayon pool.
pub(crate) fn tissue_rhs(problem: &PerfusionProblem, well: &[f64]) -> Vec<f64> {
    let [nx, ny, _] = problem.grid.dims;
    let layer = nx * ny;
    let mut rhs = vec![0.0; problem.grid.len()];
    (rhs.par_chunks_mut(layer).enumerate()).for_each(|(k, rhs)| {
        for (n, value) in rhs.iter_mut().enumerate() {
            if let Some(row) = Row::of(problem, well, n + layer * k) {
                *value = row.rhs;
            }
        }
    });
    rhs
}

/// The row of a voxel in the tissue block ([`Tissue`]).
struct Row {
    /// Its sums over its faces.
    terms: FaceTerms,
    /// Its diagonal: its faces' conductances and its wells'.
    diag: f64,
    /// Its right-hand side: the flow the held voxels drive into it and its volume source.
    rhs: f64,
}

impl Row {
    /// The row of voxel `i` of `problem`, `well` the sum of the well conductances of each voxel
    /// (empty for none); `None` for a held voxel, which is no unknown.
    ///
    /// # Panics
    ///
    /// Where a held voxel, or a voxel that is no unknown, has a volume source.
    fn of(problem: &PerfusionProblem, well: &[f64], i: usize) -> Option<Row> {
        let volume = problem.grid.voxel_um.powi(3);
        let tissue = problem.fractions.tissue(i);
        let q = (problem.volume_source.as_ref()).map_or(0.0, |s| s.at(i, tissue, volume));
        if problem.held_at(i) != 0 {
            assert!(q == 0.0, "held voxel {i} has a volume source");
            return None;
        }
        let terms = FaceTerms::of(problem, i);
        let diag = terms.all + well.get(i).copied().unwrap_or(0.0);
        // The source's voxels are unknowns ([`crate::bile::secreting`]): a source dropped here
        // would be one the flows do not carry.
        assert!(
            q == 0.0 || diag > 0.0,
            "voxel {i} has a volume source but is no unknown"
        );
        Some(Row {
            terms,
            diag,
            rhs: terms.driven + q,
        })
    }
}

/// The sums over the faces of a free voxel ([`Tissue`]'s row of it without its wells), each from
/// 0 in the order of its faces ([`neighbours`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct FaceTerms {
    /// The conductances of its faces.
    pub all: f64,
    /// Those of its faces to held voxels, whose far side is held.
    pub held: f64,
    /// The flow its held voxels drive into it with it at 0: each face to a held voxel's
    /// conductance times its boundary's pressure.
    pub driven: f64,
}

impl FaceTerms {
    /// The terms of the free voxel `i` of `problem`.
    pub(crate) fn of(problem: &PerfusionProblem, i: usize) -> FaceTerms {
        let (mut all, mut held, mut driven) = (0.0, 0.0, 0.0);
        for (j, g) in neighbours(&problem.grid, &problem.face_g, i) {
            all += g;
            let tag = problem.held_at(j);
            if tag != 0 {
                held += g;
                driven += g * problem.held_pa(tag);
            }
        }
        FaceTerms { all, held, driven }
    }
}

/// The six neighbours of voxel `i` of `grid` that it shares a face with, and the faces'
/// conductances `face_g`, in the order `-x, +x, -y, +y, -z, +z`.
pub(crate) fn neighbours<'a>(
    grid: &'a crate::Grid,
    face_g: &'a [Vec<f64>; 3],
    i: usize,
) -> impl Iterator<Item = (usize, f64)> + 'a {
    let ijk = grid.ijk(i);
    let stride = [1, grid.dims[0], grid.dims[0] * grid.dims[1]];
    (0..3).flat_map(move |d| {
        let below = (ijk[d] > 0).then(|| (i - stride[d], face_g[d][i - stride[d]]));
        let above = (ijk[d] + 1 < grid.dims[d]).then(|| (i + stride[d], face_g[d][i]));
        below.into_iter().chain(above)
    })
}
