//! Helpers of the perfusion tests on the CPU and on CUDA: the constants of the set 10 study, the
//! problems built by hand and a vessel set entering its box three times.

#![allow(dead_code)]

use contracts::Phase;
use voxel::perfusion::PerfusionSolution;
use voxel::problem::HeldBoundary;
use voxel::{Fractions, Grid, PerfusionProblem, VesselGraph};

pub mod balls;
pub mod bile;
pub mod cells;
pub mod entries;
pub mod lobule;
pub mod observe;
pub mod reference;
pub mod studies;
pub mod sweep;
pub mod transport;
pub mod trees_pde;

/// The FNV-1a hash of the bits of `values` from the hash `hash` (`0xcbf2_9ce4_8422_2325` to
/// start), each value's eight bytes from the lowest.
pub fn fnv1a(hash: u64, values: &[f64]) -> u64 {
    (values.iter())
        .flat_map(|x| x.to_bits().to_le_bytes())
        .fold(hash, |h, byte| {
            (h ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

/// A well of a problem with its links found ([`voxel::Wells::links`]): its terminal, its node,
/// its voxels in their order and their conductances.
#[derive(Debug, Clone, PartialEq)]
pub struct WellLinks {
    /// The terminal.
    pub terminal: u32,
    /// The terminal's node.
    pub node: u32,
    /// The voxels of its links (their positions in the whole grid), ascending.
    pub voxels: Vec<u64>,
    /// The conductance of each link.
    pub g: Vec<f64>,
}

/// The wells of `problem` with their links found, in their order.
pub fn wells_of(problem: &PerfusionProblem) -> Vec<WellLinks> {
    (problem.wells.wells().iter().enumerate())
        .map(|(w, well)| {
            let (voxels, g) = problem.wells.links(w, &problem.fractions);
            WellLinks {
                terminal: well.terminal,
                node: well.node,
                voxels,
                g,
            }
        })
        .collect()
}

/// The tolerance of every perfusion solve of the tests, the run's ([`contracts::PERFUSION_RTOL`]).
pub const RTOL: f64 = contracts::PERFUSION_RTOL;

/// The largest difference between `actual` and `expected` relative to the largest magnitude of
/// `expected`, both NaN at the same entries (a voxel that is no unknown).
pub fn max_relative_difference(actual: &[f64], expected: &[f64], what: &str) -> f64 {
    assert_eq!(actual.len(), expected.len(), "{what}: lengths");
    let scale = (expected.iter())
        .filter(|p| !p.is_nan())
        .fold(0.0f64, |m, p| m.max(p.abs()));
    let mut worst = 0.0f64;
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.is_nan(), e.is_nan(), "{what}: entry {i}, {a} against {e}");
        if !e.is_nan() {
            worst = worst.max((a - e).abs() / scale);
        }
    }
    worst
}

/// Checks the GPU's solution `gpu` of a problem against the CPU's `cpu`: the tissue's and the
/// nodes' pressures within `rel` of the largest pressure, the GPU's residual and imbalance within
/// the tolerance; prints the differences under `what`.
pub fn assert_matches(gpu: &PerfusionSolution, cpu: &PerfusionSolution, rel: f64, what: &str) {
    let tissue = max_relative_difference(&gpu.tissue_pa, &cpu.tissue_pa, what);
    let nodes = max_relative_difference(&gpu.node_pa, &cpu.node_pa, what);
    eprintln!(
        "{what}: tissue pressures differ by {tissue:.3e}, node pressures by {nodes:.3e} of the \
         largest; {} iterations against the CPU's {}",
        gpu.iterations, cpu.iterations
    );
    assert!(
        tissue <= rel,
        "{what}: tissue pressures differ by {tissue:e}"
    );
    assert!(nodes <= rel, "{what}: node pressures differ by {nodes:e}");
    assert!(gpu.residual <= RTOL, "{what}: residual {:e}", gpu.residual);
    // The imbalance's tolerance: at least the stated one, the rounding floor where that is
    // larger (in the trees mode the trees' stiff rows weigh in it), as the CPU's.
    let tolerance = gpu.imbalance_tolerance;
    assert!(
        tolerance >= RTOL,
        "{what}: imbalance tolerance {tolerance:e}"
    );
    let relative = (tolerance / cpu.imbalance_tolerance - 1.0).abs();
    assert!(
        relative < 1e-6,
        "{what}: imbalance tolerance {tolerance:e}, the CPU's {:e}",
        cpu.imbalance_tolerance
    );
    assert!(
        gpu.imbalance <= tolerance,
        "{what}: imbalance {:e}",
        gpu.imbalance
    );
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
    let held_tag = (0..grid.len())
        .map(|i| match grid.ijk(i)[0] {
            0 => 1,
            x if x + 1 == dims[0] => 3,
            _ => 0,
        })
        .collect();
    PerfusionProblem {
        grid,
        face_g,
        held_tag,
        held: bead_boundaries([p_low, f64::NAN, p_high]),
        wall_faces: Vec::new(),
        wells: Default::default(),
        graph: empty_graph(),
        root_pa: Vec::new(),
        fractions: Fractions::new(&grid, &[], &[], false),
        phase: Phase::Blood,
        volume_source: None,
        bile: None,
    }
}

/// [`box_with_bead_faces`] whose face conductances spread over two decades, each scaled by
/// `10^(2 u - 1)` for a `u` uniform in `[0, 1)` of a fixed sequence: rough coefficients, on
/// which the conjugate gradient converges slowly enough to meet a loose residual's tolerance
/// many iterations before the imbalance falls to its own.
pub fn rough_box(dims: [usize; 3], voxel_um: f64, p_low: f64, p_high: f64) -> PerfusionProblem {
    let mut problem = box_with_bead_faces(dims, voxel_um, p_low, p_high);
    // A 64-bit linear congruential sequence (Knuth's MMIX constants), the top 53 bits as `u`.
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    for faces in &mut problem.face_g {
        for g in faces.iter_mut() {
            state = (state.wrapping_mul(6_364_136_223_846_793_005))
                .wrapping_add(1_442_695_040_888_963_407);
            let u = (state >> 11) as f64 / (1u64 << 53) as f64;
            *g *= 10f64.powf(2.0 * u - 1.0);
        }
    }
    problem
}

/// The held boundaries of the beads mode, `A_terminal`, `P_terminal` (inflows) and `V_terminal`
/// (an outflow), at the pressures `pressures` in Pa, as [`PerfusionProblem::assemble`] gives them.
pub fn bead_boundaries(pressures: [f64; 3]) -> Vec<HeldBoundary> {
    let tags = ["A_terminal", "P_terminal", "V_terminal"];
    (tags.iter().zip(pressures))
        .map(|(&tag, pressure_pa)| HeldBoundary {
            tag: tag.into(),
            pressure_pa,
            inflow: tag != "V_terminal",
        })
        .collect()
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
        held_tag: vec![1],
        held: bead_boundaries([1000.0, f64::NAN, 500.0]),
        wall_faces: Vec::new(),
        wells: Default::default(),
        graph: empty_graph(),
        root_pa: Vec::new(),
        fractions: Fractions::from_lumen_samples(Vec::new()).unwrap(),
        phase: Phase::Blood,
        volume_source: None,
        bile: None,
    }
}

/// `n` values of either sign over 16 decades from the seed `seed` (from
/// [`sweep::random_state`]'s draws): terms whose sum in another order has other bits.
pub fn spread_values(n: usize, seed: u64) -> Vec<f64> {
    let draws = sweep::random_state(2 * n, seed);
    (draws.chunks(2))
        .map(|d| (d[0] - 0.5) * 10f64.powi((d[1] * 16.0) as i32 - 8))
        .collect()
}

/// The bytes of the root metadata `root` (`zarr.json`) of a run's store without the sections of
/// its record that differ from run to run, its `runtimes`, `infrastructure` and `run` (its start
/// and end, its command line and threads): what two runs of one study write the same.
pub fn without_run_details(root: &[u8]) -> Vec<u8> {
    let mut root: serde_json::Value = serde_json::from_slice(root).unwrap();
    let record = (root["attributes"]["voxstrata"]["provenance"].as_object_mut())
        .expect("a run's store has its record");
    for section in ["runtimes", "infrastructure", "run"] {
        assert!(record.remove(section).is_some(), "no section {section}");
    }
    serde_json::to_vec(&root).unwrap()
}
