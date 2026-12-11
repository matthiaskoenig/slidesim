//! The ideal lobules on the voxel engine.

use std::path::Path;

use contracts::{Scene, Study, lobule_voxel_study};
use voxel::VoxelError;
use voxel::run::{DeviceChoice, RunOptions, run};

/// Until the voxel engine voxelizes the lobules, a lobule study with a `voxel` section passes the
/// contract's checks and is refused before the run reads or writes anything, naming the scene's
/// format.
#[test]
fn a_lobule_study_is_refused_until_the_engine_runs_lobules() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("lobule-refused");
    if dir.exists() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
    std::fs::create_dir_all(&dir).unwrap();
    let lobules = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/lobules");
    let study = Study::load(lobules.join("spt_batched.study.json")).unwrap();
    let scene = Scene::load(&study.scene).unwrap();
    let mut mapped = lobule_voxel_study(&study, &scene, 10.0).unwrap().study;
    // The cell model's path, relative to the study, as the copy's directory sees it.
    mapped.cells.as_mut().unwrap().model = lobules.join(&study.cells.as_ref().unwrap().model);
    let path = dir.join("mapped.study.json");
    std::fs::write(&path, serde_json::to_string(&mapped).unwrap()).unwrap();
    let out = dir.join("out");
    let error = run(&path, &out, &RunOptions::new(DeviceChoice::Cpu, Some(1))).unwrap_err();
    assert!(matches!(error, VoxelError::Contract(_)), "{error}");
    assert!(
        error
            .to_string()
            .contains("does not run a scene of mesh.format lobules yet"),
        "{error}"
    );
    assert!(!out.exists(), "{error}");
    std::fs::remove_dir_all(&dir).unwrap();
}
