//! The steady perfusion solve on a CUDA device against the CPU reference: the same pressures in
//! double and single precision, the same bits on every run, and a grid too large for the device
//! refused before anything is allocated.
//!
//! Each test needs a CUDA device: without one it prints `SKIP: no CUDA device` and passes, and
//! fails where `VOXSTRATA_REQUIRE_CUDA=1` ([`voxel::testing::cuda_or_skip`]).

use std::path::Path;
use std::time::Instant;

use contracts::{MeshSource, Phase, Precision, Scene, Study};
use rayon::ThreadPoolBuilder;
use vessels::VesselTrees;
use voxel::cuda::memory::{BYTES_PER_VOXEL_MAX, GRANULE, perfusion_bytes, solve_bytes};
use voxel::fractions::{SAMPLES, tissue_of};
use voxel::perfusion::{self, IMBALANCE_CEILING, PerfusionSolution, Tolerances};
use voxel::reduce::{Accumulator, Plain, grid_sum};
use voxel::testing::{self, BallTerm, WellLinks, cuda_or_skip};
use voxel::{Device, Fractions, Grid, PerfusionProblem, VoxelError};

mod common;

use common::balls::overlapping_wells;
use common::entries::{assert_three_entries_balance, three_entries_problem};
use common::{
    RTOL, assert_matches, beads_past_32_bit_indices, box_with_bead_faces, empty_graph, fnv1a,
    max_relative_difference, rough_box,
};

/// One CPU thread: the reference.
const ONE: Device = Device::Cpu { threads: 1 };

/// `f` on a rayon pool of one thread.
fn on_one_thread<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    pool.install(f)
}

/// The problem of set 10 in a mode (`beads` or `trees`) at `voxel_um`, assembled on one thread.
fn set_10_problem(mode: &str, voxel_um: f64) -> PerfusionProblem {
    on_one_thread(|| set_10_problem_here(mode, voxel_um))
}

/// The problem of set 10 in a mode (`beads` or `trees`) at `voxel_um`, assembled on the threads
/// of the current rayon pool.
fn set_10_problem_here(mode: &str, voxel_um: f64) -> PerfusionProblem {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
    let study = Study::load(dir.join(format!("vessels_10_ged_{mode}.study.json"))).unwrap();
    let scene = Scene::load(&study.scene).unwrap();
    let MeshSource::Voxels(mut spec) = scene.mesh else {
        panic!("not a voxels scene");
    };
    spec.voxel_um = voxel_um;
    let raw = VesselTrees::load(&spec.path).unwrap();
    let perfusion = study.perfusion.unwrap();
    PerfusionProblem::assemble(&spec, &perfusion, &raw).unwrap()
}

/// Solves `problem` on `device` in `precision` on one host thread, and prints the iterations,
/// the residual, the imbalance and the wall time under `what`.
fn solve(
    what: &str,
    problem: &PerfusionProblem,
    device: &Device,
    precision: Precision,
) -> PerfusionSolution {
    let start = Instant::now();
    let solution = on_one_thread(|| perfusion::solve(problem, device, precision, RTOL)).unwrap();
    eprintln!(
        "{what}: {} voxels, {} nodes, {} iterations, residual {:.3e}, imbalance {:.3e}, {:.3} s",
        problem.grid.len(),
        problem.graph.nodes.len(),
        solution.iterations,
        solution.residual,
        solution.imbalance,
        start.elapsed().as_secs_f64(),
    );
    solution
}

#[test]
fn gpu_double_perfusion_matches_the_cpu() {
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let gpu = Device::Cuda(dev);
    for mode in ["trees", "beads"] {
        let problem = set_10_problem(mode, 1000.0);
        let what = format!("set 10 {mode} at 1000 um, double");
        let cpu = solve(&format!("{what}, CPU"), &problem, &ONE, Precision::Double);
        let on_gpu = solve(&format!("{what}, GPU"), &problem, &gpu, Precision::Double);
        assert_matches(&on_gpu, &cpu, 1e-10, &what);
    }
}

#[test]
fn gpu_perfusion_of_a_tree_entering_the_box_three_times_balances_and_matches_the_cpu() {
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let gpu = Device::Cuda(dev);
    let problem = three_entries_problem();
    let cpu = solve("three entries, CPU", &problem, &ONE, Precision::Double);
    for (precision, rel) in [(Precision::Double, 1e-10), (Precision::Single, 1e-8)] {
        let what = format!("three entries, GPU {precision:?}");
        let on_gpu = solve(&what, &problem, &gpu, precision);
        assert_three_entries_balance(&problem, &on_gpu, &what);
        assert_matches(&on_gpu, &cpu, rel, &what);
    }
}

#[test]
fn gpu_perfusion_of_overlapping_balls_cut_by_the_box_and_the_lumen_balances_and_matches_the_cpu() {
    // The implicit wells on the device: two arterial balls sharing most of their voxels and cut
    // by the lumen, a venous ball cut by the box. Each terminal's flow is that of its well's
    // links, and the roots' flows balance the terminals'.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let gpu = Device::Cuda(dev);
    let problem = overlapping_wells();
    let cpu = solve("overlapping balls, CPU", &problem, &ONE, Precision::Double);
    for (precision, rel) in [(Precision::Double, 1e-10), (Precision::Single, 1e-8)] {
        let what = format!("overlapping balls, GPU {precision:?}");
        let on_gpu = solve(&what, &problem, &gpu, precision);
        assert_matches(&on_gpu, &cpu, rel, &what);
        for w in 0..problem.wells.len() {
            let terminal = problem.wells.wells()[w].terminal as usize;
            let links: f64 = on_gpu.well_flows(&problem, w).1.iter().sum();
            let q = on_gpu.terminal_flow[terminal];
            assert!(
                (q - links).abs() <= 1e-12 * q.abs(),
                "{what}: terminal {terminal} carries {q:e}, its links {links:e}"
            );
            let expected = cpu.terminal_flow[terminal];
            assert!(
                (q - expected).abs() <= 1e-6 * expected.abs(),
                "{what}: terminal {terminal} carries {q:e}, on the CPU {expected:e}"
            );
        }
        let roots: f64 = on_gpu.root_flow.iter().sum();
        let terminals: f64 = on_gpu.terminal_flow.iter().sum();
        let inflow: f64 = on_gpu.root_flow.iter().filter(|q| **q > 0.0).sum();
        assert!(
            (roots - terminals).abs() <= 1e-9 * inflow,
            "{what}: roots {roots:e}, terminals {terminals:e}"
        );
    }
}

#[test]
fn gpu_single_perfusion_reaches_the_same_tolerance() {
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let gpu = Device::Cuda(dev);
    for mode in ["trees", "beads"] {
        let problem = set_10_problem(mode, 1000.0);
        let what = format!("set 10 {mode} at 1000 um, single");
        let cpu = solve(&format!("{what}, CPU"), &problem, &ONE, Precision::Double);
        let on_gpu = solve(&format!("{what}, GPU"), &problem, &gpu, Precision::Single);
        assert_matches(&on_gpu, &cpu, 1e-8, &what);
    }
}

/// The bits of each value, NaN included.
fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|x| x.to_bits()).collect()
}

/// Every value of a solution as bits, in a fixed order.
fn solution_bits(solution: &PerfusionSolution) -> Vec<u64> {
    let mut all = bits(&solution.tissue_pa);
    all.extend(bits(&solution.node_pa));
    for flux in &solution.face_flux {
        all.extend(bits(flux));
    }
    all.extend(bits(&solution.edge_flow));
    all.extend(bits(&solution.held_flow));
    all.extend(bits(&solution.root_flow));
    all.extend(bits(&solution.terminal_flow));
    all.extend(bits(&[solution.residual, solution.imbalance]));
    all.push(u64::from(solution.iterations));
    all
}

#[test]
fn gpu_perfusion_is_bitwise_reproducible() {
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let gpu = Device::Cuda(dev);
    for mode in ["trees", "beads"] {
        let problem = set_10_problem(mode, 1000.0);
        for precision in [Precision::Single, Precision::Double] {
            let what = format!("set 10 {mode} at 1000 um, {precision:?}");
            let first = solve(&format!("{what}, first"), &problem, &gpu, precision);
            let second = solve(&format!("{what}, second"), &problem, &gpu, precision);
            assert!(solution_bits(&first) == solution_bits(&second), "{what}");
        }
    }
}

#[test]
fn the_device_imbalance_equals_the_host_imbalance() {
    // At the CPU's solution, the imbalance and the magnitudes `S` the GPU's check sums on the
    // device (the tissue's rows in the CPU's blocks, the wells' couplings per well and over the
    // wells) have the bits of the CPU's.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for mode in ["trees", "beads"] {
        let problem = set_10_problem(mode, 1000.0);
        let what = format!("set 10 {mode} at 1000 um");
        let cpu = solve(&format!("{what}, CPU"), &problem, &ONE, Precision::Double);
        let host = on_one_thread(|| testing::perfusion_check(&problem, &cpu, None)).unwrap();
        let device = testing::perfusion_check(&problem, &cpu, Some(&dev)).unwrap();
        eprintln!("{what}: host {host:?}, device {device:?}");
        assert!(host.1 > 0.0, "{what}: {host:?}");
        assert_eq!(
            [host.0.to_bits(), host.1.to_bits()],
            [device.0.to_bits(), device.1.to_bits()],
            "{what}: host {host:?}, device {device:?}"
        );
    }
}

#[test]
fn the_device_ball_sums_are_the_cpus_segments_and_trees_bit_for_bit() {
    // Set 10's balls at 400 um, with values of either sign over 16 decades at the voxels and the
    // nodes, so that a sum in another order has other bits: each well's flow in, magnitude and
    // flow out on the device, and the sum of each segment of its box's rows it is combined from
    // (the parts a card holding part of the ball sums), have the bits of the CPU's, so that a
    // device summing a segment, a row or the rows' tree in another order fails here even where
    // the wells' sums agree. With -0.0 at every voxel and node, too: every flow in is a sum of
    // -0.0 terms, -0.0 on the CPU, which a device padding a row or a block of rows with +0.0
    // (rather than -0.0, the identity of the addition) would make +0.0.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let problem = set_10_problem("trees", 400.0);
    let spread = (
        common::spread_values(problem.grid.len(), 3),
        common::spread_values(problem.graph.nodes.len(), 5),
    );
    let zeros = (
        vec![-0.0; problem.grid.len()],
        vec![-0.0; problem.graph.nodes.len()],
    );
    // Each segment's sum by its well, its row and its place in the row, with its bits.
    let segments = |parts: &testing::BallParts| -> Vec<((usize, usize, usize), u64)> {
        let mut all = Vec::new();
        for (w, rows) in parts.segments.iter().enumerate() {
            for (r, row) in rows.iter().enumerate() {
                all.extend(
                    row.iter()
                        .enumerate()
                        .map(|(k, s)| ((w, r, k), s.to_bits())),
                );
            }
        }
        all
    };
    let cases = [("spread", &spread), ("-0.0", &zeros)];
    for (term, (name, (x_t, x_n))) in [BallTerm::Flow, BallTerm::Magnitude, BallTerm::Terminal]
        .into_iter()
        .flat_map(|term| cases.map(|case| (term, case)))
    {
        let x = (x_t.as_slice(), x_n.as_slice());
        let host = on_one_thread(|| testing::ball_parts(&problem, x, term, None)).unwrap();
        let device = testing::ball_parts(&problem, x, term, Some(&dev)).unwrap();
        let several = (host.segments.iter().flatten())
            .filter(|row| row.iter().filter(|s| !s.is_nan()).count() > 1)
            .count();
        eprintln!(
            "{term:?} of {name}: {} wells, {several} rows of several segments",
            host.sums.len()
        );
        assert!(several > 0, "{term:?}: no row of several segments");
        if name == "-0.0" && term == BallTerm::Flow {
            assert!(
                (host.sums.iter()).all(|s| s.to_bits() == (-0.0f64).to_bits()),
                "{term:?} of -0.0: the CPU's sums are not all -0.0"
            );
        }
        let (h, d) = (segments(&host), segments(&device));
        assert_eq!(d.len(), h.len(), "{term:?}: the segments");
        let differing: Vec<_> = (h.iter().zip(&d)).filter(|(h, d)| h != d).collect();
        assert!(
            differing.is_empty(),
            "{term:?} of {name}: {} segments' sums differ, the first (well, row, segment) and \
             bits on the CPU and the device: {:?}",
            differing.len(),
            differing.first()
        );
        let wells: Vec<usize> = (0..host.sums.len())
            .filter(|&w| host.sums[w].to_bits() != device.sums[w].to_bits())
            .collect();
        assert!(
            wells.is_empty(),
            "{term:?} of {name}: {} wells' sums differ, the first {:?}",
            wells.len(),
            wells.first().map(|&w| (w, host.sums[w], device.sums[w]))
        );
    }
}

/// The way of the wells' links of a solve: found walking the bins of the balls at each use where
/// `from_balls`, else read from their compact table.
fn way(from_balls: bool) -> WellLinks {
    if from_balls {
        WellLinks::Bins
    } else {
        WellLinks::Table
    }
}

/// The hash of the pressures of set 10 trees at 400 um solved on the GPU in double (the voxels',
/// then the nodes'; [`fnv1a`]) on an RTX 4090 with the NVRTC of CUDA 12, every kernel compiled
/// with `--fmad=false`: recorded with the wells' links found from the balls, before the voxels'
/// links were stored, which must keep the bits; re-pinned when the dot products became sums per
/// fixed brick of the grid (`0x77eb_36fe_d70e_cc69` before), when the sums over a ball became
/// sums of its rows' segments in a tree (`0x24ab_bab1_845e_0b1d` before) and for the calibrated
/// trees study, its permeability and the totals of every tree's terminal conductances
/// (`0xf0c4_ad35_58c1_4605` before), and when the biliary tree's lumen was carved from the tissue
/// (`0x629f_d88e_bc18_2d5d` before). Another device or NVRTC may round the V-cycle's `float` or
/// `double` operations otherwise: re-pin it there from the hash the test prints, with the links
/// from the balls, after a change that is meant to change the bits.
const TREES_400_PRESSURES: u64 = 0x47ca_3c11_0546_081e;

#[test]
fn the_table_and_the_bins_keep_the_pinned_pressures() {
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let problem = set_10_problem("trees", 400.0);
    // The links found walking the bins at each use, and read from their compact table.
    for from_balls in [true, false] {
        let what = format!("set 10 trees at 400 um, GPU double, from the balls {from_balls}");
        let solution = on_one_thread(|| {
            testing::perfusion_timed(&problem, &dev, Precision::Double, RTOL, way(from_balls))
        })
        .unwrap()
        .0;
        let hash = fnv1a(0xcbf2_9ce4_8422_2325, &solution.tissue_pa);
        let hash = fnv1a(hash, &solution.node_pa);
        eprintln!(
            "{what}: {} iterations, pressures' hash {hash:#018x}",
            solution.iterations
        );
        assert_eq!(
            hash,
            TREES_400_PRESSURES,
            "{what}: hash {hash:#018x}; the pin is the device's and NVRTC's ({}): on another, or \
             after a change meant to change the bits, re-pin TREES_400_PRESSURES to the hash of \
             the links from the balls",
            dev.name()
        );
    }
}

#[test]
fn a_grid_larger_than_the_gpu_is_refused_before_allocating() {
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    // 1600^3 voxels of 1 um: some 4.1e9 voxels, far beyond any GPU's memory, from the grid's
    // dims alone, yet within the 32-bit positions of one card's slab (a grid past them is refused
    // as such first: `a_beads_grid_past_32_bit_indices_is_refused_on_the_gpu_before_allocating`).
    let grid = Grid::new([[0.0; 3], [1600.0; 3]], 1.0).unwrap();
    assert!(grid.len() as u64 <= voxel::partition::SLAB_VOXELS_MAX);
    let free = dev.free_memory().unwrap();
    for precision in [Precision::Single, Precision::Double] {
        let needed = perfusion_bytes(grid.dims, &Default::default(), None, false, precision);
        assert!(needed > free, "{needed} bytes fit in {free}");
        match dev.ensure_fits("the perfusion solve", needed) {
            Err(VoxelError::Memory {
                part,
                needed: n,
                free: f,
            }) => {
                assert_eq!(part, "the perfusion solve");
                assert_eq!(n, needed);
                assert!(f > 0 && f <= dev.total_memory(), "{f}");
            }
            other => panic!("{precision:?}: {other:?}"),
        }
    }
    // The solve refuses it before it reads a voxel's arrays: the problem has none.
    let problem = PerfusionProblem {
        grid,
        face_g: [Vec::new(), Vec::new(), Vec::new()],
        held_tag: Vec::new(),
        held: common::bead_boundaries([1.0, f64::NAN, 0.0]),
        wall_faces: Vec::new(),
        wells: Default::default(),
        graph: empty_graph(),
        root_pa: Vec::new(),
        fractions: Fractions::from_lumen_samples(Vec::new()).unwrap(),
        phase: Phase::Blood,
        volume_source: None,
        bile: None,
    };
    let gpu = Device::Cuda(dev);
    for precision in [Precision::Single, Precision::Double] {
        match perfusion::solve(&problem, &gpu, precision, RTOL) {
            Err(VoxelError::Memory { part, needed, free }) => {
                assert_eq!(part, "the perfusion solve of the blood");
                assert_eq!(
                    needed,
                    perfusion_bytes(
                        problem.grid.dims,
                        &Default::default(),
                        None,
                        false,
                        precision
                    )
                );
                assert!(needed > free);
            }
            other => panic!("{precision:?}: {:?}", other.map(|s| s.iterations)),
        }
    }
}

/// How far the device's free memory may move between before and after a solve, the solve's own
/// memory given back, for the free memory to measure the solve alone: a granule.
const BASELINE_TOLERANCE: u64 = GRANULE;

/// How many solves may see the free memory move beyond [`BASELINE_TOLERANCE`] before the check
/// of what the driver took is skipped.
const ATTEMPTS: usize = 3;

#[test]
fn the_device_memory_of_a_solve_stays_within_its_estimate() {
    // The estimate counts each buffer rounded up to 2 MiB, the driver's large page: it bounds
    // both the bytes of the engine's buffers and what the driver takes from the free memory for
    // them (its own rounding and allocations included). The free memory is the device's, which
    // other processes on a shared GPU move too: the test runs alone (.config/nextest.toml, and
    // `device_alone` among the tests of a process), and what the driver took counts only from a
    // solve after which the free memory is back where it was, within the tolerance; after
    // `ATTEMPTS` solves without, that check is skipped with its reason printed. The engine's own
    // buffers are always checked. An idle GPU, which no other process allocates on meanwhile
    // (`CUDA_VISIBLE_DEVICES`), checks the driver's too.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let gpu = Device::Cuda(dev.clone());
    for mode in ["trees", "beads"] {
        let problem = set_10_problem(mode, 1000.0);
        for precision in [Precision::Single, Precision::Double] {
            let what = format!("set 10 {mode}, {precision:?}");
            let estimate = solve_bytes(&problem, true, precision).unwrap();
            // The kernels and the context's lazy allocations in place first.
            solve(&format!("{what}, warm"), &problem, &gpu, precision);
            let mut taken = None;
            for attempt in 1..=ATTEMPTS {
                let before = dev.free_memory().unwrap();
                dev.reset_peak_bytes();
                solve(&what, &problem, &gpu, precision);
                let peak = dev.peak_bytes();
                let lowest = dev.lowest_free_memory().unwrap();
                let after = dev.free_memory().unwrap();
                eprintln!(
                    "{what}, attempt {attempt}: buffers {peak} bytes, free memory {before} before, \
                     {lowest} at the lowest, {after} after; estimate {estimate}"
                );
                assert!(peak > 0 && peak <= estimate, "{peak} against {estimate}");
                assert_eq!(dev.live_bytes(), 0, "every buffer is freed after the solve");
                let moved = before.abs_diff(after);
                if moved <= BASELINE_TOLERANCE {
                    taken = Some((peak, before.saturating_sub(lowest)));
                    break;
                }
                eprintln!(
                    "{what}, attempt {attempt}: the free memory moved by {moved} bytes over the \
                     solve, more than {BASELINE_TOLERANCE}: another process uses the GPU"
                );
            }
            match taken {
                Some((peak, taken)) => assert!(
                    taken >= peak && taken <= estimate,
                    "{what}: taken {taken} against the buffers {peak} and the estimate {estimate}"
                ),
                None => eprintln!(
                    "SKIP {what}: what the driver took is not checked, the device's free memory \
                     moved by more than {BASELINE_TOLERANCE} bytes over each of {ATTEMPTS} solves"
                ),
            }
        }
    }
}

/// The threads of a test that assembles and solves set 10 at 200 um (.config/nextest.toml).
const THREADS: usize = 8;

#[test]
fn the_perfusion_peaks_at_its_estimate_within_64_bytes_per_voxel_in_single() {
    // Set 10 trees at 200 um (2.5e7 voxels, 33 wells, 8.2e5 links): in single precision, the
    // links found walking the bins as on a card without room for their compact table, the
    // engine's buffers take at most BYTES_PER_VOXEL_MAX bytes per voxel at the solve's peak, the
    // finest level's diagonal kept; in double the links are read from their table. In both the
    // estimate the solve checks against the free memory counts the buffers, at most 2 % above
    // (the table's 8.1 bytes per voxel of some 84 in double among them).
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let pool = ThreadPoolBuilder::new()
        .num_threads(THREADS)
        .build()
        .unwrap();
    let problem = pool.install(|| set_10_problem_here("trees", 200.0));
    let voxels = problem.grid.len() as f64;
    for precision in [Precision::Single, Precision::Double] {
        dev.reset_peak_bytes();
        let start = Instant::now();
        let table = precision == Precision::Double;
        let links = if table {
            WellLinks::Table
        } else {
            WellLinks::Bins
        };
        let (solution, _) = pool
            .install(|| testing::perfusion_timed(&problem, &dev, precision, RTOL, links))
            .unwrap();
        let seconds = start.elapsed().as_secs_f64();
        let peak = dev.peak_bytes();
        let estimate = solve_bytes(&problem, table, precision).unwrap();
        eprintln!(
            "set 10 trees at 200 um, {precision:?}: {} iterations, residual {:.3e}, imbalance \
             {:.3e} in {seconds:.3} s; the buffers {peak} bytes at the peak ({:.2} per voxel), \
             the estimate {estimate} ({:.2} per voxel, {:.4} of the peak)",
            solution.iterations,
            solution.residual,
            solution.imbalance,
            peak as f64 / voxels,
            estimate as f64 / voxels,
            estimate as f64 / peak as f64,
        );
        if precision == Precision::Single {
            assert!(
                peak as f64 / voxels <= BYTES_PER_VOXEL_MAX as f64,
                "{:.2} bytes per voxel at the peak",
                peak as f64 / voxels
            );
        }
        assert!(
            estimate >= peak && estimate as f64 <= 1.02 * peak as f64,
            "{precision:?}: the estimate {estimate} against the peak {peak}"
        );
    }
}

#[test]
fn the_table_in_single_keeps_the_bits_of_the_bins_and_peaks_at_its_estimate() {
    // In single precision a solve reads the links from their compact table where it leaves a
    // tenth of the card free (`WellLinks::Fit`), else it walks the bins. Each way keeps every bit
    // of the other, and the estimate with the table counts its buffers at most 2 % above the
    // peak, the least a solve takes (without it) below it.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let pool = ThreadPoolBuilder::new()
        .num_threads(THREADS)
        .build()
        .unwrap();
    let problem = pool.install(|| set_10_problem_here("trees", 200.0));
    assert!(problem.held_tag.is_empty(), "trees have no beads");
    let voxels = problem.grid.len() as f64;
    let mut solved = Vec::new();
    for links in [WellLinks::Bins, WellLinks::Table] {
        dev.reset_peak_bytes();
        let (solution, times) = pool
            .install(|| testing::perfusion_timed(&problem, &dev, Precision::Single, RTOL, links))
            .unwrap();
        let peak = dev.peak_bytes();
        eprintln!(
            "set 10 trees at 200 um, Single, links {links:?}: {} iterations, residual {:.3e}, \
             imbalance {:.3e}, the iterations {:.3} s; the buffers {peak} bytes at the peak \
             ({:.2} per voxel)",
            solution.iterations,
            solution.residual,
            solution.imbalance,
            times.iterations,
            peak as f64 / voxels,
        );
        solved.push((solution, peak));
    }
    let [(bins, _), (table, peak)] = <[_; 2]>::try_from(solved).unwrap();
    assert_eq!(solution_bits(&table), solution_bits(&bins));
    let least = solve_bytes(&problem, false, Precision::Single).unwrap();
    let estimate = solve_bytes(&problem, true, Precision::Single).unwrap();
    assert_eq!(
        estimate,
        perfusion_bytes(
            problem.grid.dims,
            &problem.wells.sizes(),
            None,
            false,
            Precision::Single,
        )
    );
    eprintln!(
        "the estimate with the table {estimate} ({:.2} per voxel, {:.4} of the peak), without \
         it {least} ({:.2} per voxel)",
        estimate as f64 / voxels,
        estimate as f64 / peak as f64,
        least as f64 / voxels,
    );
    assert!(
        least < estimate,
        "the table takes {least} against {estimate}"
    );
    assert!(
        estimate >= peak && estimate as f64 <= 1.02 * peak as f64,
        "the estimate {estimate} against the peak {peak}"
    );
}

#[test]
fn the_device_decodes_each_count_of_samples_as_the_host() {
    // A voxel's tissue fraction `1 - m / 64` of its `m` samples in the lumen: the kernels' float
    // the host's (`tissue_of`) bit for bit, for each of the 65 counts.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let lumen: Vec<u8> = (0..=SAMPLES as u8).collect();
    let device = testing::device_tissue_fractions(&dev, &lumen).unwrap();
    assert_eq!(device.len(), 65);
    for (&m, &t) in lumen.iter().zip(&device) {
        assert_eq!(
            t.to_bits(),
            tissue_of(m).to_bits(),
            "{m} samples: {t} on the device"
        );
    }
}

#[test]
fn single_precision_needs_less_device_memory_than_double() {
    // Without a device: the bytes per voxel of grids of a flat, a long-and-flat, an odd cubic and
    // a small shape, the multigrid unpadded. The 2 MiB granules dominate the small grid alone.
    for dims in [
        [500, 500, 65],
        [1000, 1000, 129],
        [513, 513, 513],
        [100, 100, 20],
    ] {
        let voxels = dims.iter().product::<usize>() as f64;
        let [single, double] = [Precision::Single, Precision::Double].map(|precision| {
            perfusion_bytes(dims, &Default::default(), None, false, precision) as f64 / voxels
        });
        eprintln!("{dims:?}: {single:.1} bytes per voxel in single, {double:.1} in double");
        assert!(single <= double, "{dims:?}");
        if voxels > 1e7 {
            // The faces in double either way; the search direction, the preconditioner's
            // vectors and the levels in REAL.
            assert!(single < 0.9 * double, "{dims:?}: {single} against {double}");
            assert!(double < 110.0, "{dims:?}: {double}");
            assert!(
                single <= BYTES_PER_VOXEL_MAX as f64,
                "{dims:?}: {single} bytes per voxel in single"
            );
        }
    }
}

#[test]
fn a_grid_of_one_level_solves_on_the_gpu_as_on_the_cpu() {
    // At most 8 voxels along each axis: the multigrid is its coarsest level alone, whose
    // coefficients are the operator's.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let gpu = Device::Cuda(dev);
    let problem = box_with_bead_faces([7, 5, 4], 100.0, 1000.0, 200.0);
    let cpu = solve("7x5x4 box, CPU", &problem, &ONE, Precision::Double);
    for (precision, rel) in [(Precision::Double, 1e-10), (Precision::Single, 1e-8)] {
        let what = format!("7x5x4 box, {precision:?}");
        let on_gpu = solve(&what, &problem, &gpu, precision);
        assert_matches(&on_gpu, &cpu, rel, &what);
    }
}

#[test]
fn a_2d_lobule_s_perfusion_on_the_gpu_matches_the_cpu() {
    // The 2D lobule at 5 um, one voxel thick (the multigrid coarsens x and y alone): its veins'
    // voxels held at the walls' pressures (a pressure per held tag on the device), its wall
    // faces' conductances from the distance to the wall. Both precisions match the CPU, and the
    // portal inflow leaves at the central vein.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let gpu = Device::Cuda(dev);
    let (_, _, problem, _) = on_one_thread(|| common::lobule::spt_lobule(5.0));
    assert_eq!(problem.grid.dims[2], 1);
    let cpu = solve(
        "the 2D lobule at 5 um, CPU",
        &problem,
        &ONE,
        Precision::Double,
    );
    for (precision, rel) in [(Precision::Double, 1e-10), (Precision::Single, 1e-8)] {
        let what = format!("the 2D lobule at 5 um, {precision:?}");
        let on_gpu = solve(&what, &problem, &gpu, precision);
        assert_matches(&on_gpu, &cpu, rel, &what);
        let [portal, central] = on_gpu.held_flow[..] else {
            panic!("{what}: {:?}", on_gpu.held_flow);
        };
        assert!(portal > 0.0, "{what}: portal {portal}");
        assert!(
            (portal + central).abs() <= 1e-9 * portal,
            "{what}: portal {portal}, central {central}"
        );
    }
}

#[test]
fn grids_of_odd_sides_solve_on_the_gpu_as_on_the_cpu() {
    // Several levels on a finest level of odd sides: 33x17x9 has the levels 17x9x5, 9x5x3 and
    // 5x3x2, 65^3 those of 33, 17, 9 and 5 per side; the last cells of every level have single
    // children, and the kernels of the finest level (`half_sweep_fine`, `residual_restrict_fine`,
    // `coarsen_fine`, `prolong_fine`) run on odd sides.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let gpu = Device::Cuda(dev);
    for dims in [[33, 17, 9], [65; 3]] {
        let problem = box_with_bead_faces(dims, 100.0, 1000.0, 200.0);
        let cpu = solve(
            &format!("{dims:?} box, CPU"),
            &problem,
            &ONE,
            Precision::Double,
        );
        for (precision, rel) in [(Precision::Double, 1e-10), (Precision::Single, 1e-8)] {
            let what = format!("{dims:?} box, {precision:?}");
            let on_gpu = solve(&what, &problem, &gpu, precision);
            assert_matches(&on_gpu, &cpu, rel, &what);
        }
    }
}

#[test]
fn the_gpu_holds_the_imbalance_to_its_rounding_floor_as_the_cpu() {
    // An imbalance tolerance far below the floor: the GPU's `S`, summed on the device, gives the
    // CPU's tolerance to the rounding of the sums, and both precisions converge to it.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let gpu = Device::Cuda(dev);
    let problem = box_with_bead_faces([33, 17, 9], 100.0, 1000.0, 200.0);
    let tolerances = Tolerances {
        residual: RTOL,
        imbalance: 1e-30,
        rounding: 1.0,
    };
    let on = |device: &Device, precision| {
        on_one_thread(|| perfusion::solve_with(&problem, device, precision, &tolerances)).unwrap()
    };
    let cpu = on(&ONE, Precision::Double);
    for precision in [Precision::Double, Precision::Single] {
        let solution = on(&gpu, precision);
        eprintln!(
            "{precision:?}: {} iterations, imbalance {:e}, tolerance {:e} (CPU {:e})",
            solution.iterations,
            solution.imbalance,
            solution.imbalance_tolerance,
            cpu.imbalance_tolerance
        );
        assert!(solution.imbalance <= solution.imbalance_tolerance);
        let relative = (solution.imbalance_tolerance / cpu.imbalance_tolerance - 1.0).abs();
        assert!(relative < 1e-6, "{precision:?}: {relative:e}");
    }
}

#[test]
fn a_rounding_floor_above_the_ceiling_fails_on_the_gpu() {
    // As on the CPU: pressures offset by 1e10 Pa put the imbalance's rounding floor above
    // IMBALANCE_CEILING, and the solve fails naming the cause.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let gpu = Device::Cuda(dev);
    let problem = box_with_bead_faces([33, 17, 9], 100.0, 1e10 + 1000.0, 1e10 + 200.0);
    for precision in [Precision::Double, Precision::Single] {
        let error =
            on_one_thread(|| perfusion::solve(&problem, &gpu, precision, RTOL)).unwrap_err();
        let VoxelError::ImbalanceFloor {
            floor,
            ceiling,
            inflow,
            magnitude,
        } = error
        else {
            panic!("{precision:?}: {error}")
        };
        assert_eq!(ceiling, IMBALANCE_CEILING);
        assert!(floor > ceiling, "{precision:?}: {floor:e}");
        assert!(inflow > 0.0, "{precision:?}: {inflow:e}");
        assert_eq!(floor, f64::EPSILON * magnitude / inflow);
    }
}

#[test]
fn the_imbalance_may_take_many_iterations_after_the_residual_on_the_gpu() {
    // As on the CPU: on the rough box a residual of 1e-4 holds many iterations before an
    // imbalance of 1e-12, and the solve goes on while the imbalance falls, in either precision
    // (the stall of the vessel set of 10,000 terminals per tree at 100 um in single precision).
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let gpu = Device::Cuda(dev);
    let problem = rough_box([33, 17, 9], 100.0, 1000.0, 200.0);
    let lagging = Tolerances {
        residual: 1e-4,
        imbalance: 1e-12,
        rounding: 0.0,
    };
    for precision in [Precision::Double, Precision::Single] {
        // The first iteration within the residual's tolerance, where an imbalance of 1 holds.
        let residual_only = Tolerances {
            imbalance: 1.0,
            ..lagging
        };
        let first =
            on_one_thread(|| perfusion::solve_with(&problem, &gpu, precision, &residual_only))
                .unwrap()
                .iterations;
        let solution =
            on_one_thread(|| perfusion::solve_with(&problem, &gpu, precision, &lagging)).unwrap();
        eprintln!(
            "{precision:?}: the residual within 1e-4 at iteration {first}, the imbalance {:e} \
             within 1e-12 at iteration {}",
            solution.imbalance, solution.iterations
        );
        assert!(
            solution.iterations > first + 10,
            "{precision:?}: {first} {}",
            solution.iterations
        );
        assert!(
            solution.imbalance <= 1e-12,
            "{precision:?}: {:e}",
            solution.imbalance
        );
        assert!(
            solution.residual <= 1e-4,
            "{precision:?}: {:e}",
            solution.residual
        );
    }
}

#[test]
fn an_unreachable_imbalance_stops_on_the_best_iterate_on_the_gpu() {
    // As on the CPU: 10 iterations without an imbalance below 0.9 times its lowest, the error
    // names the iterate of the lowest imbalance, within the residual's tolerance.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let gpu = Device::Cuda(dev);
    let problem = box_with_bead_faces([33, 17, 9], 100.0, 1000.0, 200.0);
    let tolerances = Tolerances {
        residual: RTOL,
        imbalance: 1e-30,
        rounding: 0.0,
    };
    for precision in [Precision::Double, Precision::Single] {
        let error = on_one_thread(|| perfusion::solve_with(&problem, &gpu, precision, &tolerances))
            .unwrap_err();
        eprintln!("{precision:?}: {error}");
        let VoxelError::Imbalance {
            solver,
            first,
            fell,
            factor,
            more,
            best,
            residual,
            imbalance,
            tolerance,
        } = error
        else {
            panic!("{precision:?}: {error}")
        };
        assert_eq!(solver, "the perfusion's conjugate gradient on the GPU");
        assert_eq!(more, 10);
        assert!(
            first <= fell && fell <= best && best <= fell + more,
            "{first} {fell} {best}"
        );
        assert_eq!(factor, 0.9);
        assert!(residual <= RTOL, "{precision:?}: {residual:e}");
        assert!(
            imbalance > 0.0 && imbalance < RTOL,
            "{precision:?}: {imbalance:e}"
        );
        assert_eq!(tolerance, 1e-30);
    }
}

/// The measurements of the report: set 10 beads at 1000, 400 and 200 um and trees at 1000, 400
/// and 200 um, in double and single precision on the GPU (the setup, the iterations and the time
/// per iteration, the finish) and in double on `VOXSTRATA_CPU_THREADS` CPU threads (default 32).
/// Run on hu-gpu with `--ignored --nocapture`.
#[test]
#[ignore = "a benchmark of minutes, for the report on a CUDA machine"]
fn gpu_perfusion_timings_on_set_10() {
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let threads = std::env::var("VOXSTRATA_CPU_THREADS")
        .ok()
        .and_then(|t| t.parse().ok())
        .unwrap_or(32);
    let cpu = Device::Cpu { threads };
    for (mode, voxel_um) in [
        ("trees", 1000.0),
        ("trees", 400.0),
        ("trees", 200.0),
        ("beads", 1000.0),
        ("beads", 400.0),
        ("beads", 200.0),
    ] {
        let problem = set_10_problem(mode, voxel_um);
        let what = format!("set 10 {mode} at {voxel_um} um");
        let reference = solve(
            &format!("{what}, CPU {threads} threads"),
            &problem,
            &cpu,
            Precision::Double,
        );
        // The wells' links read from their compact table, and found walking the bins at each use
        // (trees only).
        let ways = if mode == "trees" { 2 } else { 1 };
        for (precision, from_balls) in [Precision::Double, Precision::Single]
            .into_iter()
            .flat_map(|p| [(p, false), (p, true)].into_iter().take(ways))
        {
            let before = dev.free_memory().unwrap();
            dev.reset_peak_bytes();
            let pool = ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let start = Instant::now();
            let (on_gpu, times) = pool
                .install(|| {
                    testing::perfusion_timed(&problem, &dev, precision, RTOL, way(from_balls))
                })
                .unwrap();
            let links = if from_balls {
                "links from the bins"
            } else {
                "links from their table"
            };
            eprintln!(
                "{what}, GPU {precision:?}, {links} ({threads} host threads): {} iterations, \
                 residual {:.3e}, imbalance {:.3e}, {:.3} s: setup {:.3} s, iterations {:.3} s \
                 ({:.1} ms per iteration), finish {:.3} s",
                on_gpu.iterations,
                on_gpu.residual,
                on_gpu.imbalance,
                start.elapsed().as_secs_f64(),
                times.setup,
                times.iterations,
                1e3 * times.iterations / f64::from(on_gpu.iterations.max(1)),
                times.finish,
            );
            let tissue = max_relative_difference(&on_gpu.tissue_pa, &reference.tissue_pa, &what);
            let taken = before.saturating_sub(dev.lowest_free_memory().unwrap());
            eprintln!(
                "{what}, GPU {precision:?}: buffers {} bytes ({:.1} per voxel), taken from the \
                 free memory {taken}, estimate {}, tissue pressures differ by {tissue:.3e}",
                dev.peak_bytes(),
                dev.peak_bytes() as f64 / problem.grid.len() as f64,
                solve_bytes(&problem, true, precision).unwrap(),
            );
        }
    }
}

#[test]
fn a_beads_grid_past_32_bit_indices_is_refused_on_the_gpu_before_allocating() {
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let problem = beads_past_32_bit_indices();
    for precision in [Precision::Double, Precision::Single] {
        let error = on_one_thread(|| {
            perfusion::solve(&problem, &Device::Cuda(dev.clone()), precision, RTOL)
        })
        .unwrap_err();
        assert!(
            matches!(error, VoxelError::Capacity { count, limit, .. }
                if (count, limit) == (1 << 33, u64::from(u32::MAX))),
            "{precision:?}: {error}"
        );
        // The one card holds the grid as its slab, in 32-bit positions inside it.
        assert!(error.to_string().contains("card 0's slab"), "{error}");
        assert!(
            matches!(
                solve_bytes(&problem, true, precision),
                Err(VoxelError::Capacity { .. })
            ),
            "{precision:?}"
        );
    }
}

/// A value in [-1, 1) of index `i` and seed `seed`, fixed (a splitmix64 of them).
fn mixed(i: u64, seed: u64) -> f64 {
    let mut z = i.wrapping_add(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

#[test]
fn a_device_dot_is_the_plain_grid_sum_of_its_bricks_bit_for_bit() {
    // The device perfusion's dot product over the voxels (`brick_dot`, then `dot_tree`) against
    // the CPU's plain sum per fixed brick combined in the fixed tree, on a grid whose last bricks
    // are cut short and on one of more bricks than the tree's block has threads (1683 > 1024),
    // with values of many magnitudes, so that another order of the additions shows in the bits.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for dims in [[83, 47, 37], [520, 260, 40]] {
        let n = dims.iter().product::<usize>() as u64;
        let scale = |i: u64| 10f64.powi((i % 13) as i32 - 6);
        let a: Vec<f64> = (0..n).map(|i| mixed(i, 1) * scale(i)).collect();
        let b: Vec<f64> = (0..n).map(|i| mixed(i, 2)).collect();
        let want = (ThreadPoolBuilder::new().num_threads(4).build().unwrap())
            .install(|| grid_sum::<Plain>(dims, |v| Some(a[v as usize] * b[v as usize])));
        let got = testing::device_grid_dot(&dev, dims, &a, &b).unwrap();
        assert_eq!(
            got.to_bits(),
            want.value().to_bits(),
            "{dims:?}: {got} {}",
            want.value()
        );
    }
}
