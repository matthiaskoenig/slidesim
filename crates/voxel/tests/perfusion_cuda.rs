//! The steady perfusion solve on a CUDA device against the CPU reference: the same pressures in
//! double and single precision, the same bits on every run, and a grid too large for the device
//! refused before anything is allocated.
//!
//! Each test needs a CUDA device: without one it prints `SKIP: no CUDA device` and passes, and
//! fails where `SLIDESIM_REQUIRE_CUDA=1` ([`voxel::testing::cuda_or_skip`]).

use std::path::Path;
use std::time::Instant;

use contracts::{MeshSource, Scene, Study};
use rayon::ThreadPoolBuilder;
use vessels::VesselTrees;
use voxel::cuda::memory::perfusion_bytes;
use voxel::perfusion::{self, PerfusionSolution};
use voxel::testing::cuda_or_skip;
use voxel::{Device, Fractions, Grid, PerfusionProblem, Precision, VesselGraph, VoxelError};

/// The tolerance of every solve, that of the design.
const RTOL: f64 = 1e-10;

/// One CPU thread: the reference.
const ONE: Device = Device::Cpu { threads: 1 };

/// `f` on a rayon pool of one thread.
fn on_one_thread<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    pool.install(f)
}

/// The problem of set 10 in a mode (`beads` or `trees`) at `voxel_um`, assembled on one thread.
fn set_10_problem(mode: &str, voxel_um: f64) -> PerfusionProblem {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
    let study = Study::load(dir.join(format!("vessels_10_ged_{mode}.study.json"))).unwrap();
    let scene = Scene::load(&study.scene).unwrap();
    let MeshSource::Voxels(mut spec) = scene.mesh else {
        panic!("not a voxels scene");
    };
    spec.voxel_um = voxel_um;
    let raw = VesselTrees::load(&spec.path).unwrap();
    let perfusion = study.perfusion.unwrap();
    on_one_thread(|| PerfusionProblem::assemble(&spec, &perfusion, &raw)).unwrap()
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

/// The largest difference between `actual` and `expected` relative to the largest magnitude of
/// `expected`, both NaN at the same entries (a voxel that is no unknown).
fn max_relative_difference(actual: &[f64], expected: &[f64], what: &str) -> f64 {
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
fn assert_matches(gpu: &PerfusionSolution, cpu: &PerfusionSolution, rel: f64, what: &str) {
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
    assert!(
        gpu.imbalance < RTOL,
        "{what}: imbalance {:e}",
        gpu.imbalance
    );
}

#[test]
fn gpu_double_perfusion_matches_the_cpu() {
    let Some(dev) = cuda_or_skip() else { return };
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
fn gpu_single_perfusion_reaches_the_same_tolerance() {
    let Some(dev) = cuda_or_skip() else { return };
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
    for flows in &solution.well_flow {
        all.extend(bits(flows));
    }
    all.extend(bits(&solution.bead_flow));
    all.extend(bits(&solution.root_flow));
    all.extend(bits(&solution.terminal_flow));
    all.extend(bits(&[solution.residual, solution.imbalance]));
    all.push(u64::from(solution.iterations));
    all
}

#[test]
fn gpu_perfusion_is_bitwise_reproducible() {
    let Some(dev) = cuda_or_skip() else { return };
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
fn a_grid_larger_than_the_gpu_is_refused_before_allocating() {
    let Some(dev) = cuda_or_skip() else { return };
    // 4000^3 voxels of 1 um: some 6.4e10 voxels, far beyond any GPU, from the grid's dims alone.
    let grid = Grid::new([[0.0; 3], [4000.0; 3]], 1.0).unwrap();
    let free = dev.free_memory().unwrap();
    for precision in [Precision::Single, Precision::Double] {
        let needed = perfusion_bytes(grid.dims, 0, precision);
        assert!(needed > free, "{needed} bytes fit in {free}");
        match dev.ensure_fits(needed) {
            Err(VoxelError::Memory { needed: n, free: f }) => {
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
        bead_pa: [f64::NAN, 1.0, f64::NAN, 0.0],
        bead_tag: Vec::new(),
        wells: Vec::new(),
        graph: VesselGraph {
            nodes: Vec::new(),
            edges: Vec::new(),
            roots: Vec::new(),
            terminals: Vec::new(),
        },
        root_pa: Vec::new(),
        fractions: Fractions {
            lumen: Vec::new(),
            tissue: Vec::new(),
        },
    };
    let gpu = Device::Cuda(dev);
    for precision in [Precision::Single, Precision::Double] {
        match perfusion::solve(&problem, &gpu, precision, RTOL) {
            Err(VoxelError::Memory { needed, free }) => {
                assert_eq!(needed, perfusion_bytes(problem.grid.dims, 0, precision));
                assert!(needed > free);
            }
            other => panic!("{precision:?}: {:?}", other.map(|s| s.iterations)),
        }
    }
}

#[test]
fn the_device_buffers_of_a_solve_stay_within_its_memory_estimate() {
    let Some(dev) = cuda_or_skip() else { return };
    let gpu = Device::Cuda(dev.clone());
    for mode in ["trees", "beads"] {
        let problem = set_10_problem(mode, 1000.0);
        let wells = problem.wells.iter().map(|w| w.voxels.len()).sum();
        for precision in [Precision::Single, Precision::Double] {
            dev.reset_peak_bytes();
            solve(
                &format!("set 10 {mode}, {precision:?}"),
                &problem,
                &gpu,
                precision,
            );
            let (peak, estimate) = (
                dev.peak_bytes(),
                perfusion_bytes(problem.grid.dims, wells, precision),
            );
            eprintln!(
                "set 10 {mode}, {precision:?}: {peak} bytes on the device, estimate {estimate}"
            );
            assert!(peak > 0 && peak <= estimate, "{peak} against {estimate}");
            assert_eq!(dev.live_bytes(), 0, "every buffer is freed after the solve");
        }
    }
}

/// The measurements of the report: set 10 beads at 1000, 400 and 200 um and trees at 1000 um, in
/// double and single precision on the GPU and in double on `SLIDESIM_CPU_THREADS` CPU threads
/// (default 32). Run on hu-gpu with `--ignored --nocapture`.
#[test]
#[ignore = "a benchmark of minutes, for the report on a CUDA machine"]
fn gpu_perfusion_timings_on_set_10() {
    let Some(dev) = cuda_or_skip() else { return };
    let threads = std::env::var("SLIDESIM_CPU_THREADS")
        .ok()
        .and_then(|t| t.parse().ok())
        .unwrap_or(32);
    let gpu = Device::Cuda(dev.clone());
    let cpu = Device::Cpu { threads };
    for (mode, voxel_um) in [
        ("trees", 1000.0),
        ("beads", 1000.0),
        ("beads", 400.0),
        ("beads", 200.0),
    ] {
        let problem = set_10_problem(mode, voxel_um);
        let wells = problem.wells.iter().map(|w| w.voxels.len()).sum();
        let what = format!("set 10 {mode} at {voxel_um} um");
        let reference = solve(
            &format!("{what}, CPU {threads} threads"),
            &problem,
            &cpu,
            Precision::Double,
        );
        for precision in [Precision::Double, Precision::Single] {
            dev.reset_peak_bytes();
            let pool = ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let start = Instant::now();
            let on_gpu = pool
                .install(|| perfusion::solve(&problem, &gpu, precision, RTOL))
                .unwrap();
            eprintln!(
                "{what}, GPU {precision:?} ({threads} host threads): {} iterations, residual \
                 {:.3e}, imbalance {:.3e}, {:.3} s",
                on_gpu.iterations,
                on_gpu.residual,
                on_gpu.imbalance,
                start.elapsed().as_secs_f64()
            );
            let tissue = max_relative_difference(&on_gpu.tissue_pa, &reference.tissue_pa, &what);
            eprintln!(
                "{what}, GPU {precision:?}: {} bytes on the device ({:.1} per voxel), estimate \
                 {}, tissue pressures differ by {tissue:.3e}",
                dev.peak_bytes(),
                dev.peak_bytes() as f64 / problem.grid.len() as f64,
                perfusion_bytes(problem.grid.dims, wells, precision),
            );
        }
    }
}
