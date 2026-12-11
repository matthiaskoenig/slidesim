//! The set 10 trees study with the bile phase, for the bile solve's tests on the CPU and on CUDA:
//! the scene, the blood's perfusion, the bile with the tests' permeability and the vessel set,
//! and the two problems with the secretion.

use std::path::{Path, PathBuf};

use contracts::{Bile, FieldSpec, MeshSource, Perfusion, Precision, Scene, Study, VoxelSpec};
use rayon::ThreadPoolBuilder;
use vessels::VesselTrees;
use voxel::bile::{self, Phases};
use voxel::perfusion::{self, PerfusionSolution};
use voxel::{Device, PerfusionProblem};

use super::studies;

/// The permeability of the bile phase in um^2 the tests take.
pub const BILE_K: f64 = 1e-3;

/// The relative tolerance of the tests' solves, the run's ([`contracts::PERFUSION_RTOL`]).
pub const BILE_RTOL: f64 = contracts::PERFUSION_RTOL;

/// One CPU thread: the reference.
pub const ONE: Device = Device::Cpu { threads: 1 };

/// `f` on a rayon pool of `threads` threads.
pub fn on_threads<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    pool.install(f)
}

/// The scene's voxel grid of the set 10 trees study at `voxel_um`, its perfusion, the bile of
/// the defaults with `k` [`BILE_K`], and the vessel set.
pub fn set_10_bile(voxel_um: f64) -> (VoxelSpec, Perfusion, Bile, VesselTrees) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
    let study = Study::load(dir.join("vessels_10_ged_trees.study.json")).unwrap();
    let scene = Scene::load(&study.scene).unwrap();
    let MeshSource::Voxels(mut spec) = scene.mesh else {
        panic!("not a voxels scene");
    };
    spec.voxel_um = voxel_um;
    let raw = VesselTrees::load(&spec.path).unwrap();
    let bile: Bile = serde_json::from_value(serde_json::json!({ "k": BILE_K })).unwrap();
    (spec, study.perfusion.unwrap(), bile, raw)
}

/// The blood's and the bile's problems of the set 10 trees study at `voxel_um` with the
/// secretion `rate_per_s` ([`bile::assemble`]), assembled on one thread.
pub fn set_10_phases(voxel_um: f64, rate_per_s: f64) -> Phases {
    let (spec, perfusion, mut bile, raw) = set_10_bile(voxel_um);
    bile.secretion_per_s = rate_per_s;
    on_threads(1, || bile::assemble(&spec, &perfusion, &bile, &raw)).unwrap()
}

/// `problem` solved on `device` in `precision` to [`BILE_RTOL`] on one host thread; prints the
/// iterations, the residual and the imbalance under `what`.
pub fn solve(
    what: &str,
    problem: &PerfusionProblem,
    device: &Device,
    precision: Precision,
) -> PerfusionSolution {
    let solution = on_threads(1, || {
        perfusion::solve(problem, device, precision, BILE_RTOL)
    })
    .unwrap();
    eprintln!(
        "{what}: {} voxels, {} nodes, {} iterations, residual {:.3e}, imbalance {:.3e} \
         (tolerance {:.3e})",
        problem.grid.len(),
        problem.graph.nodes.len(),
        solution.iterations,
        solution.residual,
        solution.imbalance,
        solution.imbalance_tolerance,
    );
    solution
}

/// The flow in um^3/s into the domain at the roots of `problem`'s tree `letter` in `solution`:
/// positive into the trees, negative out of them.
pub fn root_flow(problem: &PerfusionProblem, solution: &PerfusionSolution, letter: &str) -> f64 {
    (problem.graph.roots.iter().zip(&solution.root_flow))
        .filter(|(root, _)| root.tree.letter() == letter)
        .map(|(_, &q)| q)
        .sum()
}

/// The field `ged_bile` of the bile phase at `initial` mM, advected and diffusing at 300 um^2/s
/// (the blood field's of the shipped studies).
pub fn bile_field(initial: f64) -> FieldSpec {
    serde_json::from_value(serde_json::json!({
        "id": "ged_bile",
        "phase": "bile",
        "advection": true,
        "diffusion": 300.0,
        "initial": initial
    }))
    .unwrap()
}

/// The shipped study of set 10 trees at `voxel_um` with the bile phase of the tests (`bile` of
/// `k` [`BILE_K`], the other keys their defaults) and, after its blood field `ged`, the bile
/// field `ged_bile` ([`bile_field`]) at `bile_initial` mM, over `outputs` (the last `time.end`),
/// changed by `change`, written into `dir` ([`studies::shipped_study`]). Returns its path.
pub fn bile_study(
    dir: &Path,
    voxel_um: f64,
    bile_initial: f64,
    outputs: &[f64],
    change: impl FnOnce(&mut serde_json::Value),
) -> PathBuf {
    studies::shipped_study(dir, "trees", voxel_um, |study| {
        study["bile"] = serde_json::json!({ "k": BILE_K });
        let field = serde_json::to_value(bile_field(bile_initial)).unwrap();
        study["fields"].as_array_mut().unwrap().push(field);
        study["time"]["end"] = serde_json::Value::from(*outputs.last().unwrap());
        study["time"]["outputs"] = serde_json::Value::from(outputs);
        change(study);
    })
}
