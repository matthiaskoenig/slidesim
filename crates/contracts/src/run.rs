//! The information of a run ([`RunInfo`]): the attributes of the group `run` of `result/4`
//! (`schemas/result-4-run.schema.json`), and what the browser build serves.
//!
//! The stores are published: the information names no path of the machine it was written on, no
//! user and no host. Every path of the study and the scene is its file name alone (as `study`
//! and `scene` of the root attributes), and so is every part of a PETSc option with a `/`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{MeshSource, PartitionSummary, Scene, SolverSummary, Study, ThreadsSummary};

/// The attributes of the group `run` of `result/4`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RunInfo {
    /// The file name of the study file the run was started with.
    pub study_file: String,
    /// The study as run, its paths their file names.
    pub study: Study,
    /// The scene of the study, its paths their file names.
    pub scene: Scene,
    /// The build of voxstrata which ran it.
    pub voxstrata: BuildInfo,
    /// The version of sbmlsim-core, whose engine or kernel runs the cell models.
    pub sbmlsim_core: String,
    /// The PETSc options of the command line (after `--`), a part with a `/` its file name.
    pub petsc_options: Vec<String>,
    /// The solver settings in effect (`solver` of the summary).
    pub solver: SolverSummary,
    /// The MPI processes.
    #[schemars(range(min = 1))]
    pub processes: usize,
    /// The threads of process 0 (`threads` of the summary).
    pub threads: ThreadsSummary,
    /// How the mesh is split over the processes (`partition` of the summary).
    pub partition: PartitionSummary,
    /// The wall time of process 0 in each phase so far, s (`phases` of the summary): final once
    /// `finished` is set.
    pub phases: BTreeMap<String, f64>,
    /// When the run started, UTC, `YYYY-MM-DDTHH:MM:SSZ`.
    pub started: String,
    /// When it finished, UTC; absent for a run which has not (or ended early).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished: Option<String>,
}

/// A build of voxstrata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BuildInfo {
    /// The version of the crate.
    pub version: String,
    /// The git commit it was built from (12 hex digits), `unknown` outside a git checkout.
    pub commit: String,
}

/// The JSON schema of [`RunInfo`].
pub fn schema_run() -> serde_json::Value {
    serde_json::to_value(schemars::schema_for!(RunInfo)).expect("schema is JSON")
}

/// The time `seconds` after the Unix epoch (UTC) as `YYYY-MM-DDTHH:MM:SSZ`, rounded down to the
/// second.
pub fn utc_text(seconds: u64) -> String {
    let (days, rest) = (seconds / 86_400, seconds % 86_400);
    // Howard Hinnant's civil_from_days, for days since 1970-01-01.
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    )
}

/// The last component of `path`, or `path` itself without one.
fn file_name(path: &Path) -> PathBuf {
    path.file_name()
        .map_or_else(|| path.to_path_buf(), PathBuf::from)
}

impl Study {
    /// The study with each of its paths (`scene`, `cells.model`) cut to its file name and each
    /// part of `solver.petsc_options` with a `/` cut to what follows its last `/`
    /// ([`without_directories`]), as the run information holds it.
    pub fn without_directories(&self) -> Study {
        let mut study = self.clone();
        study.scene = file_name(&study.scene);
        study.solver.petsc_options = without_directories(&study.solver.petsc_options);
        if let Some(cells) = &mut study.cells {
            cells.model = file_name(&cells.model);
        }
        study
    }
}

impl Study {
    /// The JSON `value` of a study file with each of its paths cut as
    /// [`Study::without_directories`] cuts them (`scene`, `cells.model`, the parts of
    /// `solver.petsc_options` with a `/`), the rest as written: no default is filled in.
    pub fn json_without_directories(value: &mut serde_json::Value) {
        for pointer in ["/scene", "/cells/model"] {
            cut_to_file_name(value.pointer_mut(pointer));
        }
        if let Some(serde_json::Value::String(options)) = value.pointer_mut("/solver/petsc_options")
        {
            *options = without_directories(options);
        }
    }
}

impl Scene {
    /// The JSON `value` of a scene file with each of its paths cut as
    /// [`Scene::without_directories`] cuts them (of the mesh source and of the maps), the rest as
    /// written.
    pub fn json_without_directories(value: &mut serde_json::Value) {
        cut_to_file_name(value.pointer_mut("/mesh/path"));
        if let Some(serde_json::Value::Array(maps)) = value.get_mut("maps") {
            for map in maps {
                cut_to_file_name(map.get_mut("path"));
            }
        }
    }
}

/// The path `value`, where it is a string, cut to its file name ([`file_name`]).
fn cut_to_file_name(value: Option<&mut serde_json::Value>) {
    if let Some(serde_json::Value::String(path)) = value {
        *path = file_name(Path::new(path.as_str()))
            .to_string_lossy()
            .into_owned();
    }
}

impl Scene {
    /// The scene with each of its paths (of the mesh source and of the maps) cut to its file
    /// name, as the run information holds it.
    pub fn without_directories(&self) -> Scene {
        let mut scene = self.clone();
        match &mut scene.mesh {
            MeshSource::Gmsh { path } | MeshSource::Polygons { path, .. } => {
                *path = file_name(path);
            }
            MeshSource::Vessels(spec) => spec.path = file_name(&spec.path),
            MeshSource::Voxels(spec) => spec.path = file_name(&spec.path),
            MeshSource::Lobules(_) => {}
        }
        for map in &mut scene.maps {
            map.path = file_name(&map.path);
        }
        scene
    }
}

/// The PETSc options `options` with each whitespace-separated part which holds a `/` cut to what
/// follows its last `/` (`-log_view :/home/x/log.txt` names `log.txt`), the parts joined by one
/// space, as the run information holds them.
pub fn without_directories(options: &str) -> String {
    options
        .split_whitespace()
        .map(|part| part.rsplit('/').next().unwrap_or(part))
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::{utc_text, without_directories};
    use crate::{Scene, Study};

    /// Every path of a study and of a scene, and every part of the study's PETSc options with a
    /// `/`, is cut to its file name: no directory of the machine is left.
    #[test]
    fn studies_and_scenes_lose_their_directories() {
        let study: Study = serde_json::from_value(serde_json::json!({
            "version": "study/1",
            "scene": "/home/u/x/scene.json",
            "fields": [{"id": "c", "diffusion": 1.0}],
            "cells": {
                "model": "/home/u/models/m.xml", "time_unit_s": 1.0,
                "species": [{"species": "A", "field": "c"}],
                "volumes": {"blood": "Vb", "cells": "Vc"}, "parameters": [], "split_step": 1.0
            },
            "time": {"end": 1.0, "dt": 1.0, "outputs": [0.0, 1.0]},
            "solver": {"petsc_options": "-ksp_type cg -log_view :/home/u/log.txt"}
        }))
        .unwrap();
        let cut = study.without_directories();
        assert_eq!(cut.scene, std::path::Path::new("scene.json"));
        assert_eq!(cut.cells.unwrap().model, std::path::Path::new("m.xml"));
        assert_eq!(cut.solver.petsc_options, "-ksp_type cg -log_view log.txt");
        let scene: Scene = serde_json::from_value(serde_json::json!({
            "version": "scene/1", "dimension": 2, "units": {"length": "um"},
            "mesh": {"format": "gmsh", "path": "/home/u/meshes/a.msh"},
            "maps": [{"id": "z", "path": "/home/u/maps/z.zarr", "units": "1",
                      "um_per_px": 1.0, "origin_um": [0.0, 0.0]}]
        }))
        .unwrap();
        let text = serde_json::to_string(&scene.without_directories()).unwrap();
        assert!(!text.contains("/home/") && text.contains("a.msh") && text.contains("z.zarr"));
    }

    /// The JSON of a study file and of a scene file loses the directories of its paths as the
    /// structs do, the rest of it as written.
    #[test]
    fn study_and_scene_files_lose_their_directories() {
        let study = serde_json::json!({
            "version": "study/1",
            "scene": "/home/u/x/scene.json",
            "fields": [{"id": "c", "diffusion": 1.0}],
            "cells": {
                "model": "/home/u/models/m.xml", "time_unit_s": 1.0,
                "species": [{"species": "A", "field": "c"}],
                "volumes": {"blood": "Vb", "cells": "Vc"}, "parameters": [], "split_step": 1.0
            },
            "time": {"end": 1.0, "dt": 1.0, "outputs": [0.0, 1.0]},
            "solver": {"petsc_options": "-ksp_type cg -log_view :/home/u/log.txt"}
        });
        let mut cut = study.clone();
        Study::json_without_directories(&mut cut);
        let typed: Study = serde_json::from_value(study).unwrap();
        assert_eq!(
            serde_json::from_value::<Study>(cut.clone()).unwrap(),
            typed.without_directories()
        );
        assert_eq!(cut["scene"], "scene.json");
        assert_eq!(cut["time"]["outputs"], serde_json::json!([0.0, 1.0]));
        assert!(
            cut.get("perfusion").is_none(),
            "no default filled in: {cut}"
        );
        for mesh in [
            serde_json::json!({"format": "gmsh", "path": "/home/u/meshes/a.msh"}),
            serde_json::json!({"format": "voxels", "path": "/home/u/sets/set_10/",
                               "bounds_um": [[0, 0, 0], [1, 1, 1]], "voxel_um": 1.0,
                               "terminals": "beads"}),
        ] {
            let scene = serde_json::json!({
                "version": "scene/1", "dimension": 3, "units": {"length": "um"},
                "mesh": mesh,
                "maps": [{"id": "z", "path": "/home/u/maps/z.zarr", "units": "1",
                          "um_per_px": 1.0, "origin_um": [0.0, 0.0]}]
            });
            let mut cut = scene.clone();
            Scene::json_without_directories(&mut cut);
            let typed: Scene = serde_json::from_value(scene).unwrap();
            assert_eq!(
                serde_json::from_value::<Scene>(cut.clone()).unwrap(),
                typed.without_directories()
            );
            assert!(!cut.to_string().contains("/home/"), "{cut}");
        }
    }

    /// A study and a scene read with the bytes of their files are those the files load as.
    #[test]
    fn a_study_and_a_scene_read_with_their_bytes() {
        let dir = std::env::temp_dir().join(format!("contracts-read-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let study = dir.join("s.study.json");
        let text = r#"{"version": "study/1", "scene": "s.scene.json",
            "fields": [{"id": "c", "diffusion": 1.0}],
            "time": {"end": 1.0, "dt": 1.0, "outputs": [0.0, 1.0]}}"#;
        std::fs::write(&study, text).unwrap();
        let scene = dir.join("s.scene.json");
        let scene_text = r#"{"version": "scene/1", "dimension": 2, "units": {"length": "um"},
            "mesh": {"format": "gmsh", "path": "a.msh"}}"#;
        std::fs::write(&scene, scene_text).unwrap();
        let (read, bytes) = Study::read(&study).unwrap();
        assert_eq!(bytes, text.as_bytes());
        assert_eq!(read, Study::load(&study).unwrap());
        let (read, bytes) = Scene::read(&scene).unwrap();
        assert_eq!(bytes, scene_text.as_bytes());
        assert_eq!(read, Scene::load(&scene).unwrap());
        assert!(Study::read(dir.join("missing.json")).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Dates of the calendar, leap days and the turn of a century among them.
    #[test]
    fn utc_text_is_the_calendar() {
        assert_eq!(utc_text(0), "1970-01-01T00:00:00Z");
        assert_eq!(utc_text(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(utc_text(1_798_761_599), "2026-12-31T23:59:59Z");
        assert_eq!(utc_text(4_107_542_400), "2100-03-01T00:00:00Z");
    }

    #[test]
    fn options_lose_their_directories() {
        assert_eq!(without_directories("-ksp_monitor"), "-ksp_monitor");
        assert_eq!(without_directories(":/home/x/log.txt"), "log.txt");
        assert_eq!(without_directories("a /b/c d"), "a c d");
        assert_eq!(
            without_directories("-ksp_type cg\t-log_view  ascii:/home/u/x.txt\n"),
            "-ksp_type cg -log_view x.txt"
        );
    }
}
