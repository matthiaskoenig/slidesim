//! The 2D lobule of rings 0 (`testdata/studies/lobules/scene.json`) with the SPT study
//! (`spt_batched.study.json`) mapped to the voxel engine: its voxels and its perfusion problem.

use std::path::{Path, PathBuf};

use contracts::{LobuleSpec, MeshSource, Scene, Study, lobule_voxel_study};
use voxel::lobule::LobuleVoxels;
use voxel::{PerfusionProblem, VoxelError};

/// The directory of the lobule studies.
pub fn lobules_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/lobules")
}

/// `f` on a rayon pool of one thread, so that a test takes the one CPU it states.
pub fn on_one_thread<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(f)
}

/// The lobules of `spec` in `dimension` voxelized at `voxel_um` on one thread.
pub fn voxelize(
    spec: &LobuleSpec,
    dimension: u8,
    voxel_um: f64,
) -> Result<LobuleVoxels, VoxelError> {
    on_one_thread(|| LobuleVoxels::new(spec, dimension, voxel_um))
}

/// The 2D lobule voxelized at `voxel_um` with the SPT study mapped at that edge, on one thread:
/// the scene's lobule spec, the voxels, the perfusion problem (the study's portal and central
/// pressures, the isotropic `k_across` 0.0175 um^2) and the mapped study.
pub fn spt_lobule(voxel_um: f64) -> (LobuleSpec, LobuleVoxels, PerfusionProblem, Study) {
    let study = Study::load(lobules_dir().join("spt_batched.study.json")).unwrap();
    let scene = Scene::load(&study.scene).unwrap();
    let mapped = lobule_voxel_study(&study, &scene, voxel_um).unwrap().study;
    let MeshSource::Lobules(spec) = scene.mesh else {
        panic!("the SPT study's scene is no lobules scene");
    };
    let voxels = voxelize(&spec, scene.dimension, voxel_um).unwrap();
    let perfusion = mapped.perfusion.as_ref().unwrap();
    let problem =
        on_one_thread(|| PerfusionProblem::assemble_lobule(&voxels, &spec, perfusion)).unwrap();
    (spec, voxels, problem, mapped)
}

/// The lobule study `name` (`testdata/studies/lobules/<name>`), as JSON, changed by `change`,
/// written into `dir` under its own name with its scene and its cell model by their absolute
/// paths. Returns the study's path.
pub fn lobule_study(
    dir: &Path,
    name: &str,
    change: impl FnOnce(&mut serde_json::Value),
) -> PathBuf {
    let lobules = lobules_dir();
    let text = std::fs::read_to_string(lobules.join(name)).unwrap();
    let mut study: serde_json::Value = serde_json::from_str(&text).unwrap();
    let absolute = |relative: &serde_json::Value| {
        let path = lobules.join(relative.as_str().unwrap());
        serde_json::Value::from(path.canonicalize().unwrap().display().to_string())
    };
    study["scene"] = absolute(&study["scene"]);
    if let Some(cells) = study.get_mut("cells") {
        cells["model"] = absolute(&cells["model"]);
    }
    change(&mut study);
    let path = dir.join(name);
    std::fs::write(&path, study.to_string()).unwrap();
    path
}

/// The 3D slab of 75 um (`lobules3d/slab_h75.scene.json`), by its absolute path.
pub fn slab_h75() -> PathBuf {
    let path = lobules_dir().join("../lobules3d/slab_h75.scene.json");
    path.canonicalize().unwrap()
}
