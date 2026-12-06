//! The shipped voxel studies of set 10 as the run tests write them: into a scratch directory,
//! with their scene at a voxel size of the test's choosing and the vessel set by its absolute
//! path.

use std::path::{Path, PathBuf};

use serde_json::Value;

/// An empty directory for the test `name` of the test binary `binary`, under the target's
/// temporary directory.
pub fn scratch(binary: &str, name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("voxel-{binary}-{name}"));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The shipped study of set 10 in `mode` (`beads` or `trees`) at `voxel_um`, changed by
/// `change`, written into `dir` as `<mode>.study.json` with its scene `<mode>.scene.json` (the
/// vessel set by its absolute path). Returns the study's path.
pub fn shipped_study(
    dir: &Path,
    mode: &str,
    voxel_um: f64,
    change: impl FnOnce(&mut Value),
) -> PathBuf {
    let voxels = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
    let read = |name: &str| -> Value {
        serde_json::from_str(&std::fs::read_to_string(voxels.join(name)).unwrap()).unwrap()
    };
    let mut scene = read(&format!("vessels_10_ged_{mode}.scene.json"));
    let set = voxels.join(scene["mesh"]["path"].as_str().unwrap());
    scene["mesh"]["path"] = Value::from(set.canonicalize().unwrap().display().to_string());
    scene["mesh"]["voxel_um"] = Value::from(voxel_um);
    let mut study = read(&format!("vessels_10_ged_{mode}.study.json"));
    study["scene"] = Value::from(format!("{mode}.scene.json"));
    change(&mut study);
    std::fs::write(dir.join(format!("{mode}.scene.json")), scene.to_string()).unwrap();
    let path = dir.join(format!("{mode}.study.json"));
    std::fs::write(&path, study.to_string()).unwrap();
    path
}
