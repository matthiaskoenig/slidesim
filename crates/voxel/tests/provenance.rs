//! The record of a run ([`voxel::provenance`]): the build of the engine, the host of a run on the
//! CPU, the input files and their digests, the record and the input files a run's store holds,
//! and the description of each of its images.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use contracts::{
    GADOXETATE_R1_CELLS, ImageInfo, ImageKind, MriProtocol, Parameter, Provenance, Study,
    VoxelResultMeta,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use voxel::VoxelError;
use voxel::cells::ModelInfo;
use voxel::provenance::images::{Geometry, RunContext, StudyKeys, cell_state_info, property_info};
use voxel::provenance::{
    RESOLVED_STUDY, command_line, engine_record, infrastructure, input_file, run_inputs,
    stored_name, vessel_set,
};
use voxel::run::{DeviceChoice, RunOptions, run, run_with, run_with_perfusion_rtol};
use voxel::store::RESULT_STORE;
use zarrs::array::Array;
use zarrs::filesystem::FilesystemStore;

mod common;

use common::bile::bile_study;
use common::cells::{bolus, cells_section, study_cells, two_links};
use common::studies::{scratch, shipped_named_study, shipped_study};

#[test]
fn the_engine_record_names_this_build() {
    let engine = engine_record();
    eprintln!("{engine:?}");
    assert_eq!(engine.version, env!("CARGO_PKG_VERSION"));
    if let Some(commit) = &engine.commit {
        assert_eq!(commit.len(), 40, "{commit}");
        assert!(
            commit
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
            "{commit}"
        );
    } else {
        assert_eq!(engine.dirty, None, "no commit, no dirty state");
    }
    assert!(
        ["debug", "release"].contains(&engine.profile.as_str()),
        "{}",
        engine.profile
    );
    assert!(engine.rustc.starts_with("rustc "), "{}", engine.rustc);
    assert!(engine.cuda);
}

#[test]
fn the_infrastructure_of_a_cpu_run_has_no_devices() {
    let machine = infrastructure(&[]);
    eprintln!("{machine:?}");
    assert!(!machine.host.is_empty());
    assert!(!machine.os.is_empty());
    assert!(!machine.kernel.is_empty());
    assert!(!machine.cpu.is_empty());
    assert!(machine.cores >= 1, "{}", machine.cores);
    assert!(machine.memory_bytes > 0, "{}", machine.memory_bytes);
    assert!(machine.devices.is_empty());
}

/// The SHA-256 of `bytes` in lowercase hex digits.
fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[test]
fn an_input_file_is_named_by_its_file_name_with_its_digest_and_size() {
    let dir = scratch("provenance", "input-file");
    let path = dir.join("abc.json");
    std::fs::write(&path, "abc").unwrap();
    let file = input_file(&path, Some("inputs/abc.json")).unwrap();
    assert_eq!(file.name, "abc.json");
    // The SHA-256 of "abc" (FIPS 180-2, B.1).
    assert_eq!(
        file.sha256,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(file.bytes, 3);
    assert_eq!(file.stored.as_deref(), Some("inputs/abc.json"));
    assert!(input_file(&dir.join("missing.json"), None).is_err());
}

#[test]
fn a_vessel_set_s_digest_is_that_of_the_listing_of_its_graphs() {
    // `sha256sum graphs/*.arrow | sha256sum` in the set's directory: the files the run reads of
    // it, in the order of their names.
    let set = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies/vessels/Rectangle_quad_10")
        .canonicalize()
        .unwrap();
    let mut listing = String::new();
    let mut bytes = 0;
    for tree in ["A", "B", "P", "T", "V"] {
        let content = std::fs::read(set.join(format!("graphs/{tree}.arrow"))).unwrap();
        bytes += content.len() as u64;
        listing += &format!("{}  graphs/{tree}.arrow\n", sha256(&content));
    }
    let record = vessel_set(&set).unwrap();
    assert_eq!(record.name, "Rectangle_quad_10");
    assert_eq!(record.sha256, sha256(listing.as_bytes()));
    assert_eq!(record.bytes, bytes);
    assert_eq!(record.stored, None);
}

#[test]
fn a_command_line_names_no_directories() {
    let args = ["/usr/local/bin/voxstrata", "run", "/home/u/a.study.json"]
        .into_iter()
        .chain(["--out=/home/u/out/", "--device", "cpu", "rel/b.json", "/"])
        .map(String::from)
        .collect::<Vec<_>>();
    assert_eq!(
        command_line(&args),
        [
            "voxstrata",
            "run",
            "a.study.json",
            "out",
            "--device",
            "cpu",
            "b.json",
            "/"
        ]
    );
}

/// The root attributes of the store in `out`, as JSON and as read.
fn root_attributes(out: &Path) -> (Value, VoxelResultMeta) {
    let file = out.join(RESULT_STORE).join("zarr.json");
    let root: Value = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    let json = root["attributes"]["voxstrata"].clone();
    let meta: VoxelResultMeta = serde_json::from_value(json.clone()).unwrap();
    meta.check().unwrap();
    (json, meta)
}

/// The values of the array `path` (`/a/b`) of the store in `out`.
fn store_array<T: zarrs::array::ElementOwned>(out: &Path, path: &str) -> Vec<T> {
    let storage = Arc::new(FilesystemStore::new(out.join(RESULT_STORE)).unwrap());
    let array = Array::open(storage, path).unwrap();
    array.retrieve_array_subset(&array.subset_all()).unwrap()
}

/// The vessel pieces of the store in `out` per tree, by the letter of the tree.
fn store_pieces(out: &Path) -> BTreeMap<String, u64> {
    let file = out.join(RESULT_STORE).join("vessels/zarr.json");
    let group: Value = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    let letters: Vec<String> =
        serde_json::from_value(group["attributes"]["trees"].clone()).unwrap();
    let mut pieces = BTreeMap::new();
    for tree in store_array::<u8>(out, "/vessels/tree") {
        *pieces.entry(letters[tree as usize].clone()).or_default() += 1;
    }
    pieces
}

/// The sum over the voxels of level 0 of the store's `tissue_fraction` in `out` times the volume
/// of a voxel of `voxel_um`.
fn store_tissue_um3(out: &Path, voxel_um: f64) -> f64 {
    let tissue = store_array::<f32>(out, "/properties/tissue_fraction/0");
    let sum: f64 = (tissue.iter())
        .filter(|t| t.is_finite())
        .map(|&t| f64::from(t))
        .sum();
    sum * voxel_um.powi(3)
}

/// Asserts that the stored copy `copy` of the JSON file `file` is the file with its paths cut to
/// their names by `cut`, the rest as written.
fn assert_copy_without_directories(copy: &Path, file: &Path, cut: fn(&mut Value)) {
    let read =
        |path: &Path| -> Value { serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap() };
    let mut expected = read(file);
    cut(&mut expected);
    assert_eq!(read(copy), expected, "{copy:?}");
}

/// The directories of the machine, which no stored file names.
const DIRECTORIES: [&str; 3] = ["/home", "/datam2", "/tmp"];

/// Asserts that no file under `dir` names a directory of the machine ([`DIRECTORIES`]) and that
/// no string of a JSON file there starts with `/`.
fn assert_names_no_directory(dir: &Path) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let bytes = std::fs::read(&path).unwrap();
        let text = String::from_utf8_lossy(&bytes);
        for directory in DIRECTORIES {
            assert!(!text.contains(directory), "{directory} in {path:?}");
        }
        if let Ok(json) = serde_json::from_slice::<Value>(&bytes) {
            let absolute = absolute_strings(&json);
            assert!(absolute.is_empty(), "{path:?}: {absolute:?}");
        }
    }
}

/// The strings of `value` that start with `/`, at any depth.
fn absolute_strings(value: &Value) -> Vec<&str> {
    match value {
        Value::String(s) => (s.starts_with('/'))
            .then_some(s.as_str())
            .into_iter()
            .collect(),
        Value::Array(items) => items.iter().flat_map(absolute_strings).collect(),
        Value::Object(map) => map.values().flat_map(absolute_strings).collect(),
        _ => Vec::new(),
    }
}

/// Whether `a` and `b` agree to `rtol` of `b`.
fn close(a: f64, b: f64, rtol: f64) -> bool {
    (a - b).abs() <= rtol * b.abs()
}

/// The record of a run in `out`, as JSON and as read: its paths none of the machine's.
fn record(out: &Path) -> (Value, Provenance) {
    let (json, meta) = root_attributes(out);
    let text = json["provenance"].to_string();
    for directory in DIRECTORIES {
        assert!(!text.contains(directory), "{directory} in {text}");
    }
    let absolute = absolute_strings(&json["provenance"]);
    assert!(absolute.is_empty(), "{absolute:?}");
    (
        json["provenance"].clone(),
        meta.provenance.expect("a run's record"),
    )
}

#[test]
fn a_run_s_store_holds_its_record_and_inputs() {
    // A CPU run of set 10 with trees at 1000 um over 1 s, its study naming its scene and its
    // scene the vessel set by their absolute paths, started by a command line whose paths the
    // record cuts to their names: the store's record names the study, the scene and the vessel
    // set by the digests of their files, holds the study and the scene with their paths cut to
    // their names and the study as loaded under inputs/, none of which names a directory of the
    // machine, the grid, its composition as the store's properties and vessel pieces have it,
    // the run's runtimes and its end.
    let dir = scratch("provenance", "record");
    let scene = dir.join("vessels_10_ged_trees.scene.json");
    let study = shipped_study(&dir, "trees", 1000.0, |study| {
        study["time"]["end"] = Value::from(1.0);
        study["time"]["outputs"] = json!([0.0, 1.0]);
        study["scene"] = Value::from(scene.display().to_string());
    });
    let out = dir.join("out");
    let command = ["/opt/bin/voxstrata", "run", &study.display().to_string()].map(String::from);
    let options = RunOptions {
        command: command.to_vec(),
        ..RunOptions::new(DeviceChoice::Cpu, Some(1))
    };
    let summary = run(&study, &out, &options).unwrap();
    let (json, record) = record(&out);
    eprintln!("{}", serde_json::to_string_pretty(&json).unwrap());

    // The inputs: the study and the scene by the digests of their files, stored by name with
    // their paths cut to their names, and the study as loaded.
    let inputs = out.join(RESULT_STORE).join("inputs");
    let name = study.file_name().unwrap().to_str().unwrap();
    let simulation = &record.simulation;
    let stored = format!("inputs/{name}");
    assert_eq!(simulation.study, input_file(&study, Some(&stored)).unwrap());
    let scene_name = "vessels_10_ged_trees.scene.json";
    let stored_scene = format!("inputs/{scene_name}");
    assert_eq!(
        simulation.scene,
        input_file(&scene, Some(&stored_scene)).unwrap()
    );
    assert_copy_without_directories(&inputs.join(name), &study, Study::json_without_directories);
    assert_copy_without_directories(
        &inputs.join(scene_name),
        &scene,
        contracts::Scene::json_without_directories,
    );
    assert_names_no_directory(&inputs);
    // The stored study loads with the stored scene beside it.
    let copy = Study::load(inputs.join(name)).unwrap();
    assert_eq!(copy.scene, inputs.join(scene_name));
    contracts::Scene::load(&copy.scene).unwrap();
    let vessels = simulation.vessels.as_ref().unwrap();
    assert_eq!(vessels.name, "Rectangle_quad_10");
    assert_eq!(vessels.stored, None);
    assert_eq!(simulation.cell_model, None);
    let mut stored: Vec<String> = (std::fs::read_dir(&inputs).unwrap())
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    stored.sort();
    assert_eq!(stored, [RESOLVED_STUDY, scene_name, name]);
    // The study as loaded: it loads again from the store, its scene the copy beside it, and is
    // the record's settings.
    let resolved = Study::load(inputs.join(RESOLVED_STUDY)).unwrap();
    assert_eq!(resolved.scene, inputs.join(scene_name));
    assert_eq!(
        serde_json::to_value(resolved.without_directories()).unwrap(),
        record.settings
    );
    assert_eq!(record.settings["scene"], scene_name);

    // The engine, the grid and its composition.
    assert_eq!(record.engine, engine_record());
    let grid = summary.grid;
    assert_eq!(record.voxels.dims, grid.dims);
    assert_eq!(record.voxels.min_um, grid.min_um);
    assert_eq!(record.voxels.voxel_um, grid.voxel_um);
    assert_eq!(record.voxels.levels, contracts::level_dims(grid.dims));
    assert_eq!(
        record.voxels.voxels,
        grid.dims.iter().product::<usize>() as u64
    );
    let composition = &record.composition;
    let tissue_um3 = store_tissue_um3(&out, grid.voxel_um);
    assert!(
        close(composition.tissue_um3, tissue_um3, 1e-9),
        "{} against {tissue_um3}",
        composition.tissue_um3
    );
    let voxels = grid.dims.iter().product::<usize>() as u64;
    assert!(composition.tissue_voxels > 0 && composition.tissue_voxels <= voxels);
    let porosity = resolved.fields[0].porosity.clone();
    let contracts::Coefficient::Constant(porosity) = porosity else {
        panic!("a constant porosity: {porosity:?}");
    };
    assert!(close(composition.blood_um3, porosity * tissue_um3, 1e-9));
    assert_eq!(composition.bile_um3, None);
    assert_eq!(composition.secreting_voxels, None);
    assert_eq!(composition.held_voxels, 0);
    let pieces = store_pieces(&out);
    assert_eq!(composition.pieces, pieces);
    assert_eq!(pieces.keys().collect::<Vec<_>>(), ["A", "P", "V"]);
    assert_eq!(
        composition.pieces.values().sum::<u64>(),
        summary.perfusion.nodes as u64
    );
    for tree in ["A", "P", "V"] {
        assert!(composition.lumen_um3[tree] > 0.0, "{tree}: {composition:?}");
        assert!(composition.terminals[tree] > 0, "{tree}: {composition:?}");
        assert!(composition.roots[tree] > 0, "{tree}: {composition:?}");
    }

    // The run, its runtimes and the machine.
    let run = &record.run;
    assert_eq!(run.command, ["voxstrata", "run", name]);
    assert_eq!((run.threads, run.ranks), (1, 1));
    let ended = run.ended_utc.as_deref().expect("the run's end");
    assert!(run.started_utc.as_str() <= ended, "{run:?}");
    assert_eq!(run.started_utc.len(), "2026-12-09T10:00:00Z".len());
    let runtimes = record.runtimes.as_ref().expect("the run's runtimes");
    assert_eq!(runtimes.phases["transport"], summary.phases.transport);
    // The record's runtimes are taken as the store finishes; the summary's output and total
    // also hold the last write of the store's record.
    let phases = &summary.phases;
    assert!(
        runtimes.phases["output"] < phases.output,
        "{runtimes:?} {phases:?}"
    );
    assert!(
        runtimes.phases["total"] < phases.total,
        "{runtimes:?} {phases:?}"
    );
    assert!(
        phases.total - runtimes.phases["total"] < 1.0,
        "{runtimes:?} {phases:?}"
    );
    assert_eq!(runtimes.phases.len(), 8, "{runtimes:?}");
    let fields: Vec<&str> = runtimes.fields.iter().map(|f| f.field.as_str()).collect();
    assert_eq!(fields, ["ged"]);
    assert_eq!(
        runtimes.fields[0].steps_s,
        summary.transport[0].timings.steps
    );
    assert!(
        runtimes.host_peak_bytes.is_some_and(|b| b > 0),
        "{runtimes:?}"
    );
    assert!(runtimes.device_peak_bytes.is_empty());
    assert!(record.infrastructure.devices.is_empty());
    assert!(record.infrastructure.cores >= 1);
}

#[test]
fn a_bile_run_s_record_has_the_bile() {
    // Set 10 with trees and the bile phase at 1000 um over 1 s on the CPU: the record has the
    // bile's volume, the bile's fraction of the tissue's, the voxels that secrete and the
    // biliary tree B.
    let dir = scratch("provenance", "bile");
    let study = bile_study(&dir, 1000.0, 1.0, &[0.0, 1.0], |_| {});
    let out = dir.join("out");
    run(&study, &out, &RunOptions::new(DeviceChoice::Cpu, Some(1))).unwrap();
    let (_, record) = record(&out);
    let composition = &record.composition;
    let fraction = record.settings["bile"]["fraction"].as_f64().unwrap();
    let bile = composition.bile_um3.expect("the bile's volume");
    assert!(
        close(bile, fraction * composition.tissue_um3, 1e-12),
        "{bile}"
    );
    let secreting = composition
        .secreting_voxels
        .expect("the voxels that secrete");
    assert!(
        secreting > 0 && secreting <= composition.tissue_voxels,
        "{secreting} of {}",
        composition.tissue_voxels
    );
    assert_eq!(composition.pieces, store_pieces(&out));
    assert!(composition.pieces["B"] > 0, "{composition:?}");
    assert!(composition.lumen_um3["B"] > 0.0, "{composition:?}");
    assert_eq!(composition.roots["B"], 1, "{composition:?}");
}

#[test]
fn a_failed_run_leaves_no_record() {
    // A run of set 10 with beads at 1000 um whose store holds its record and its inputs once
    // created, and whose field's directory the test then turns into a file: the writer's first
    // write of the field fails, and the run removes its store, the record and the inputs with
    // it.
    let dir = scratch("provenance", "failed");
    let study = shipped_study(&dir, "beads", 1000.0, |study| {
        study["time"]["end"] = Value::from(1.0);
        study["time"]["outputs"] = json!([0.0, 1.0]);
    });
    let out = dir.join("out");
    let error = run_with(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cpu, Some(1)),
        |store| {
            let (_, meta) = root_attributes(store.parent().unwrap());
            let record = meta
                .provenance
                .expect("the record from the store's creation");
            assert_eq!(record.runtimes, None);
            assert_eq!(record.run.ended_utc, None);
            assert!(store.join("inputs").join(RESOLVED_STUDY).is_file());
            let field = store.join("fields/ged");
            std::fs::remove_dir_all(&field).unwrap();
            std::fs::write(&field, "").unwrap();
        },
    )
    .unwrap_err();
    eprintln!("{error}");
    assert!(matches!(error, VoxelError::Store(_)), "{error}");
    assert!(
        !out.join(RESULT_STORE).exists(),
        "the failed run left its store"
    );
}

#[test]
fn a_study_with_cells_is_stored_without_directories() {
    // The shipped study of set 10 with cells, its scene, its cell model and its vessel set named
    // by their absolute paths: the store's copies of the study and the scene name them by their
    // file names, the cell model is copied as written, and the record has each file's digest.
    let dir = scratch("provenance", "cells-inputs");
    let scene = dir.join("vessels_10_ged_trees_cells.scene.json");
    let study_path = shipped_named_study(&dir, "vessels_10_ged_trees_cells", 1000.0, |study| {
        study["scene"] = Value::from(scene.display().to_string());
    });
    let (study, study_bytes) = Study::read(&study_path).unwrap();
    let (scene_spec, scene_bytes) = contracts::Scene::read(&study.scene).unwrap();
    let contracts::MeshSource::Voxels(spec) = &scene_spec.mesh else {
        panic!("a voxel scene");
    };
    let model = study.cells.as_ref().unwrap().model.clone();
    assert!(model.is_absolute(), "{model:?}");
    let model_bytes = std::fs::read(&model).unwrap();
    let inputs = run_inputs(
        &study_path,
        &study,
        &study_bytes,
        &scene_bytes,
        Some(&model_bytes),
        Some(&spec.path),
    )
    .unwrap();
    let model_name = model.file_name().unwrap().to_str().unwrap().to_string();
    let simulation = &inputs.simulation;
    let stored = |name: &str| Some(format!("inputs/{name}"));
    let name = "vessels_10_ged_trees_cells.study.json";
    assert_eq!(
        simulation.study,
        input_file(&study_path, stored(name).as_deref()).unwrap()
    );
    let scene_name = "vessels_10_ged_trees_cells.scene.json";
    assert_eq!(
        simulation.scene,
        input_file(&scene, stored(scene_name).as_deref()).unwrap()
    );
    assert_eq!(
        simulation.cell_model,
        Some(input_file(&model, stored(&model_name).as_deref()).unwrap())
    );
    let out = dir.join("inputs");
    std::fs::create_dir_all(&out).unwrap();
    let mut names = Vec::new();
    for (name, bytes) in &inputs.files {
        std::fs::write(out.join(name), bytes).unwrap();
        names.push(name.as_str());
    }
    names.sort();
    assert_eq!(
        names,
        [model_name.as_str(), RESOLVED_STUDY, scene_name, name]
    );
    assert_copy_without_directories(
        &out.join(name),
        &study_path,
        Study::json_without_directories,
    );
    assert_copy_without_directories(
        &out.join(scene_name),
        &scene,
        contracts::Scene::json_without_directories,
    );
    assert_eq!(
        std::fs::read(out.join(&model_name)).unwrap(),
        std::fs::read(&model).unwrap()
    );
    let copy = Study::load(out.join(name)).unwrap();
    assert_eq!(copy.cells.unwrap().model, Path::new(&model_name));
    assert_names_no_directory(&out);
}

#[test]
fn an_input_of_any_name_runs_and_its_copy_has_a_plain_name_of_its_own() {
    // A study named with a space and its scene named as the study's copy would be: the record
    // names each by its own name, the store holds the copies by plain names of their own, the
    // scene's taking a suffix, and the stored study names the stored scene, beside which it
    // loads.
    let dir = scratch("provenance", "any-names");
    let study = shipped_study(&dir, "beads", 1000.0, |study| {
        study["time"]["end"] = Value::from(1.0);
        study["time"]["outputs"] = json!([0.0, 1.0]);
        study["scene"] = Value::from("my_plain.json");
    });
    std::fs::rename(
        dir.join("vessels_10_ged_beads.scene.json"),
        dir.join("my_plain.json"),
    )
    .unwrap();
    let spaced = dir.join("my plain.json");
    std::fs::rename(&study, &spaced).unwrap();
    let out = dir.join("out");
    run(&spaced, &out, &RunOptions::new(DeviceChoice::Cpu, Some(1))).unwrap();
    let (_, record) = record(&out);
    let simulation = &record.simulation;
    assert_eq!(simulation.study.name, "my plain.json");
    assert_eq!(
        simulation.study.stored.as_deref(),
        Some("inputs/my_plain.json")
    );
    assert_eq!(simulation.scene.name, "my_plain.json");
    assert_eq!(
        simulation.scene.stored.as_deref(),
        Some("inputs/my_plain-2.json")
    );
    let inputs = out.join(RESULT_STORE).join("inputs");
    let stored = Study::load(inputs.join("my_plain.json")).unwrap();
    assert_eq!(stored.scene, inputs.join("my_plain-2.json"));
    contracts::Scene::load(&stored.scene).unwrap();
    let resolved: Value =
        serde_json::from_slice(&std::fs::read(inputs.join(RESOLVED_STUDY)).unwrap()).unwrap();
    assert_eq!(resolved["scene"], "my_plain-2.json");
}

#[test]
fn a_copy_s_name_is_plain_and_its_own() {
    let taken = |names: &[&str]| names.iter().map(|n| n.to_string()).collect::<Vec<_>>();
    for (name, others, copy) in [
        ("study.json", &[][..], "study.json"),
        ("my plain.study.json", &[], "my_plain.study.json"),
        (".hidden.json", &[], "_hidden.json"),
        ("Leber_\u{fc}.xml", &[], "Leber__.xml"),
        ("zarr.json", &["zarr.json"], "zarr-2.json"),
        ("a b.json", &["a_b.json", "a_b-2.json"], "a_b-3.json"),
    ] {
        let got = stored_name(name, &taken(others));
        assert_eq!(got, copy, "{name}");
        assert!(contracts::is_input_name(&got), "{got}");
    }
}

#[test]
fn a_failed_last_write_of_the_record_leaves_no_store() {
    // A run whose store's root metadata the test turns into a directory once the store is
    // created: the last write of the record, its runtimes and its end, fails, and the run
    // removes its store.
    let dir = scratch("provenance", "failed-finish");
    let study = shipped_study(&dir, "beads", 1000.0, |study| {
        study["time"]["end"] = Value::from(1.0);
        study["time"]["outputs"] = json!([0.0, 1.0]);
    });
    let out = dir.join("out");
    let error = run_with(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cpu, Some(1)),
        |store| {
            let root = store.join("zarr.json");
            std::fs::remove_file(&root).unwrap();
            std::fs::create_dir(&root).unwrap();
        },
    )
    .unwrap_err();
    eprintln!("{error}");
    assert!(matches!(error, VoxelError::Store(_)), "{error}");
    assert!(
        !out.join(RESULT_STORE).exists(),
        "the failed run left its store"
    );
    assert!(
        !out.join("summary.json").exists(),
        "the failed run left a summary"
    );
}

/// The description of the image group `path` (`fields/mri`) of the store in `out`, its attribute
/// `voxstrata`: valid by the schema `schemas/image-info.schema.json` and read.
fn description(out: &Path, path: &str) -> ImageInfo {
    let file = out.join(RESULT_STORE).join(path).join("zarr.json");
    let group: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    let info = &group["attributes"]["voxstrata"];
    let schema: Value =
        serde_json::from_str(include_str!("../../../schemas/image-info.schema.json")).unwrap();
    assert_eq!(
        schema,
        contracts::schema_image_info(),
        "the schema is current"
    );
    let validator = jsonschema::validator_for(&schema).unwrap();
    let errors: Vec<String> = validator.iter_errors(info).map(|e| e.to_string()).collect();
    assert!(errors.is_empty(), "{path}: {errors:?} in {info}");
    serde_json::from_value(info.clone()).unwrap()
}

/// The field strength of the tests' MRI in T.
const FIELD_T: f64 = 3.0;

/// The r1 of the lumen of A, P and V the tests' study gives the agent `ged`, in 1/(mM s).
const R1_LUMEN: f64 = 7.0;

/// Set 10 trees at 1000 um with the bile phase over 1 s in `dir`: the blood's field `ged` with
/// the bolus at A's and P's roots, the bile's `ged_bile`, the cells of the variant of the bile
/// phase linked to both at a split step of 0.5 s (its `rtol` given, its `atol` the default), MRI
/// at level 1 and 3 T with TR given, the rest of the sequence and the tissue the defaults, of `ged`
/// (its cell species `ged`, its r1 in the lumen [`R1_LUMEN`], the rest the defaults) and of
/// `ged_bile` (the defaults) and, where `ct`, CT of `ged`. Returns the store's output directory
/// once run on the CPU.
fn observed_bile_run(dir: &Path, ct: bool) -> std::path::PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let (spec, study_dir) = two_links();
    let model = study_dir.join(&spec.model).canonicalize().unwrap();
    let study = bile_study(dir, 1000.0, 0.0, &[0.0, 1.0], |study| {
        let mut cells = cells_section();
        cells["model"] = Value::from(model.display().to_string());
        cells["species"] = serde_json::to_value(&spec.species).unwrap();
        cells["volumes"]["bile"] = Value::from("Vbi");
        cells["split_step"] = Value::from(0.5);
        // `atol` left to the contract's default.
        cells.as_object_mut().unwrap().remove("atol");
        study["cells"] = cells;
        // TR given at its default's value, T1 and the rest left to the contract.
        let mri = json!({
            "level": 1,
            "field_t": FIELD_T,
            "tr_s": 0.1,
            "agents": [
                {"field": "ged", "cell_species": "ged", "r1": {"lumen": R1_LUMEN}},
                {"field": "ged_bile"},
            ],
        });
        study["voxel"] = json!({"precision": "double", "inflow": bolus("trees"), "mri": mri});
        if ct {
            study["voxel"]["ct"] = json!({
                "hu0": 40.0,
                "agents": [{"field": "ged", "cell_species": "ged", "k": [25.0, 27.0, 31.0]}],
            });
        }
    });
    let out = dir.join("out");
    run(&study, &out, &RunOptions::new(DeviceChoice::Cpu, Some(2))).unwrap();
    out
}

/// The parameter `name` of `info`.
fn parameter<'a>(info: &'a ImageInfo, name: &str) -> &'a Parameter {
    (info.derivation.parameters.iter())
        .find(|p| p.name == name)
        .unwrap_or_else(|| panic!("no parameter {name} in {:?}", info.derivation.parameters))
}

#[test]
fn the_mri_says_where_its_signal_comes_from() {
    // The bile study with cells and MRI at 1000 um: the description of `mri` names each agent's
    // concentration per compartment the signal reads (`ged` in the blood and the lumen of A, P
    // and V, its cell species in the cells, `ged_bile` in the bile and the lumen of B), the
    // sequence's parameters, and each r1 the signal takes with its source: the tables of
    // Ziemian et al. 2021 at 3 T, the gadoxetate model's in the cells, the study's own in the
    // lumen; its level the protocol's.
    let dir = scratch("provenance", "mri");
    let out = observed_bile_run(&dir, false);
    let info = description(&out, "fields/mri");
    eprintln!("{}", serde_json::to_string_pretty(&info).unwrap());
    assert_eq!(info.kind, ImageKind::Observation);
    assert_eq!(info.derivation.level, Some(1));
    for text in [
        "ged in the blood, the lumen of A, the lumen of P, the lumen of V and the cells; ged_bile \
         in the bile and the lumen of B",
        "Level 1 is the MRI volume, each of its voxels the mean signal of the 2 x 2 x 2 voxels",
    ] {
        assert!(
            info.description.contains(text),
            "{text}: {}",
            info.description
        );
    }
    let inputs: Vec<(&str, &str, &str)> = (info.derivation.inputs.iter())
        .map(|i| {
            let compartment = i.compartment.as_deref().unwrap();
            (i.name.as_str(), compartment, i.role.as_str())
        })
        .collect();
    let read = "agent concentration";
    assert_eq!(
        inputs,
        [
            ("ged", "blood", read),
            ("ged", "lumen of A", read),
            ("ged", "lumen of P", read),
            ("ged", "lumen of V", read),
            ("cells.ged", "cells", read),
            ("ged_bile", "bile", read),
            ("ged_bile", "lumen of B", read),
        ]
    );
    let ziemian = Some("10.1002/nbm.4401");
    let protocol = MriProtocol {
        field_t: Some(FIELD_T),
        ..MriProtocol::default()
    };
    let blood = protocol.blood_r1().unwrap();
    assert_eq!(blood, 6.4);
    for (name, value, doi, citation) in [
        ("r1 of ged in blood", blood, ziemian, "Ziemian"),
        ("r1 of ged in lumen of A", R1_LUMEN, None, "the study"),
        ("r1 of ged in lumen of V", R1_LUMEN, None, "the study"),
        (
            "r1 of ged in cells",
            GADOXETATE_R1_CELLS,
            None,
            "the parameter r1_ged (relaxivity of ged) of the cell model gdeobdtpa_liver_bile",
        ),
        ("r1 of ged_bile in bile", 5.6, ziemian, "Ziemian"),
        ("r1 of ged_bile in lumen of B", 5.6, ziemian, "Ziemian"),
    ] {
        let p = parameter(&info, name);
        assert_eq!(p.value, value, "{name}");
        assert_eq!(p.units, "1/(mM s)", "{name}");
        let source = p.source.as_ref().unwrap();
        assert_eq!(source.doi.as_deref(), doi, "{name}");
        assert!(source.citation.contains(citation), "{name}: {source:?}");
    }
    assert_eq!(protocol.bile_r1(), Some(5.6));
    let r2s = parameter(&info, "r2* of ged_bile in bile");
    // An r2* the study gives none of is the contract's default 0.
    assert_eq!(r2s.value, 0.0);
    let citation = &r2s.source.as_ref().unwrap().citation;
    assert!(
        citation.starts_with("the default of voxstrata's study contract: an agent's r2*"),
        "{citation}"
    );
    // A value the study's file gives cites the study, one it leaves out the contract's default
    // and what it is: the gadoxetate model's protocol, the tissue's T1 and T2*.
    let default = "the default of voxstrata's study contract: ";
    let protocol_default = "of the gadoxetate model's protocol";
    let tissue =
        "of the liver tissue without agent of the gadoxetate model, a property of the tissue";
    for (name, value, units, cites) in [
        ("TR", 0.1, "s", None),
        ("field strength", FIELD_T, "T", None),
        ("TE", 0.005, "s", Some(protocol_default)),
        ("flip angle", 80.0, "deg", Some(protocol_default)),
        ("M0", 1.0, "", Some(protocol_default)),
        ("T1", 0.55, "s", Some(tissue)),
        ("T2*", 0.045, "s", Some(tissue)),
    ] {
        let p = parameter(&info, name);
        assert_eq!((p.value, p.units.as_str()), (value, units), "{name}");
        let citation = &p.source.as_ref().unwrap().citation;
        match cites {
            None => assert_eq!(citation, "the study", "{name}"),
            Some(what) => {
                assert!(citation.starts_with(default), "{name}: {citation}");
                assert!(citation.ends_with(what), "{name}: {citation}");
            }
        }
    }
}

#[test]
fn every_image_of_a_store_has_its_description() {
    // The bile study with cells, MRI and CT at 1000 um, and set 10 with beads (the bead tags):
    // every field and property of each store has its description, valid by its schema, with a
    // name, units and a paragraph of what it is.
    let dir = scratch("provenance", "every-image");
    let trees = observed_bile_run(&dir.join("trees"), true);
    let beads_dir = dir.join("beads");
    std::fs::create_dir_all(&beads_dir).unwrap();
    let beads = shipped_study(&beads_dir, "beads", 1000.0, |study| {
        study["time"]["end"] = Value::from(1.0);
        study["time"]["outputs"] = json!([0.0, 1.0]);
    });
    let beads_out = beads_dir.join("out");
    let options = RunOptions::new(DeviceChoice::Cpu, Some(2));
    run_with_perfusion_rtol(&beads, &beads_out, &options, 1e-9).unwrap();
    let mut seen = Vec::new();
    for out in [&trees, &beads_out] {
        let (_, meta) = root_attributes(out);
        let fields = meta.fields.iter().map(|f| (format!("fields/{f}"), f));
        let properties = (meta.properties.iter()).map(|p| (format!("properties/{p}"), p));
        for (path, name) in fields.chain(properties) {
            let info = description(out, &path);
            assert!(!info.long_name.is_empty(), "{path}");
            assert!(!info.description.is_empty(), "{path}");
            assert!(!info.derivation.method.is_empty(), "{path}");
            let (kind, units) = match name.as_str() {
                "ged" | "ged_bile" => (ImageKind::Field, "mM"),
                "mri" => (ImageKind::Observation, ""),
                "ct" => (ImageKind::Observation, "HU"),
                "pressure" | "pressure_bile" => (ImageKind::Property, "Pa"),
                "lumen_fraction" | "tissue_fraction" | "held_tag" => (ImageKind::Property, ""),
                name if name.starts_with("velocity") => (ImageKind::Property, "um/s"),
                name if name.starts_with("cells.") => (ImageKind::CellState, "mM"),
                name => panic!("an image {name} the test does not know"),
            };
            assert_eq!((info.kind, info.units.as_str()), (kind, units), "{path}");
            seen.push(name.clone());
        }
    }
    // The trees run: its blood's field in the lumen of A, P and V, its bile's in B's, its
    // perfusion solved to 1e-10, the bile's fraction the contract's default and its k the
    // study's.
    let ged = description(&trees, "fields/ged");
    let text = "in the lumen of the vessel pieces of A, P and V (vessels/ged)";
    assert!(ged.description.contains(text), "{}", ged.description);
    let ged_bile = description(&trees, "fields/ged_bile");
    let text = "in the lumen of the vessel pieces of B (vessels/ged_bile)";
    assert!(
        ged_bile.description.contains(text),
        "{}",
        ged_bile.description
    );
    let pressure = description(&trees, "properties/pressure").derivation.method;
    assert!(
        pressure.contains("relative residual of 1e-10"),
        "{pressure}"
    );
    assert!(pressure.contains("trees A, P and V"), "{pressure}");
    let bile = description(&trees, "properties/pressure_bile");
    let citation = |p: &Parameter| p.source.clone().unwrap().citation;
    assert_eq!(citation(parameter(&bile, "permeability")), "the study");
    let fraction = citation(parameter(&bile, "bile fraction"));
    assert!(
        fraction.starts_with("the default of voxstrata's study contract: "),
        "{fraction}"
    );
    assert!(fraction.contains("Blouin"), "{fraction}");
    assert_eq!(citation(parameter(&ged, "porosity")), "the study");
    // The beads run: no lumen anywhere, its perfusion solved to 1e-9.
    let ged = description(&beads_out, "fields/ged");
    assert!(!ged.description.contains("lumen"), "{}", ged.description);
    let method = &ged.derivation.method;
    assert!(!method.contains("vessel pieces"), "{method}");
    let pressure = description(&beads_out, "properties/pressure")
        .derivation
        .method;
    assert!(pressure.contains("relative residual of 1e-9"), "{pressure}");
    assert!(pressure.contains("beads"), "{pressure}");
    let lumen = description(&beads_out, "properties/lumen_fraction");
    assert!(lumen.description.contains("none"), "{}", lumen.description);
    assert!(
        lumen.derivation.parameters.is_empty(),
        "no samples where none are taken"
    );
    assert!(
        pressure.contains("pressures of the voxels by"),
        "{pressure}"
    );
    let velocity = description(&beads_out, "properties/velocity_x").description;
    assert!(velocity.contains("a bead holds"), "{velocity}");
    // The shipped beads study brings ged in at its beads' tags, held at 0.5 mM.
    for tag in ["A_terminal", "P_terminal"] {
        let held = (ged.derivation.inputs.iter())
            .find(|i| i.name == tag)
            .unwrap_or_else(|| panic!("{tag}: {:?}", ged.derivation.inputs));
        assert_eq!(held.role, "the concentration held at the inflow");
        assert_eq!(
            parameter(&ged, &format!("concentration at {tag}")).value,
            0.5
        );
    }
    for name in [
        "ged",
        "ged_bile",
        "cells.ged",
        "mri",
        "ct",
        "pressure",
        "pressure_bile",
        "velocity_bile_z",
        "tissue_fraction",
        "held_tag",
    ] {
        assert!(seen.iter().any(|s| s == name), "{name} not among {seen:?}");
    }
}

#[test]
fn a_shipped_study_says_where_its_agent_enters_and_what_drives_its_blood() {
    // The shipped trees study as it is, but over 1 s, on the CPU: `ged` enters held at 0.5 mM at
    // A's and P's roots, the blood's pressure names each root's pressure the solve held, V's
    // from the study and A's and P's from the vessel set's root nodes, and the record says the
    // device and the precision asked for and used.
    let dir = scratch("provenance", "shipped");
    let study = shipped_study(&dir, "trees", 1000.0, |study| {
        study["time"]["end"] = Value::from(1.0);
        study["time"]["outputs"] = json!([0.0, 1.0]);
    });
    let out = dir.join("out");
    let summary = run(&study, &out, &RunOptions::new(DeviceChoice::Cpu, Some(2))).unwrap();
    let ged = description(&out, "fields/ged");
    for tag in ["A_root", "P_root"] {
        let held = (ged.derivation.inputs.iter())
            .find(|i| i.name == tag)
            .unwrap_or_else(|| panic!("{tag}: {:?}", ged.derivation.inputs));
        assert_eq!(held.compartment.as_deref(), Some("blood"));
        assert_eq!(held.role, "the concentration held at the inflow");
        let p = parameter(&ged, &format!("concentration at {tag}"));
        assert_eq!((p.value, p.units.as_str()), (0.5, "mM"));
        assert_eq!(p.source.as_ref().unwrap().citation, "the study");
    }
    let pressure = description(&out, "properties/pressure");
    let (_, record) = record(&out);
    let set = &record.simulation.vessels.as_ref().unwrap().name;
    for root in &summary.perfusion.roots {
        let p = parameter(&pressure, &format!("pressure at {}", root.tag));
        assert_eq!(p.value, root.pressure_pa, "{}", root.tag);
        let citation = &p.source.as_ref().unwrap().citation;
        let expected = match root.tag.as_str() {
            "V_root" => "the study".to_string(),
            _ => format!("the vessel set {set}, the pressure of its root node"),
        };
        assert_eq!(citation, &expected, "{}", root.tag);
    }
    let tags: Vec<&str> = summary
        .perfusion
        .roots
        .iter()
        .map(|r| r.tag.as_str())
        .collect();
    assert_eq!(tags, ["A_root", "P_root", "V_root"]);
    let velocity = description(&out, "properties/velocity_x").description;
    assert!(!velocity.contains("bead"), "{velocity}");
    let run = &record.run;
    assert_eq!(run.device_requested, contracts::DeviceChoice::Cpu);
    assert_eq!(run.device_used, contracts::VoxelDevice::Cpu);
    assert_eq!(run.precision_requested, contracts::Precision::Single);
    assert_eq!(run.precision_used, contracts::Precision::Double);
    assert_eq!(run.threads, 2);
}

#[test]
fn a_property_of_no_description_is_an_error() {
    // A name of no property of a run's store, a property of the bile of a study without it, or
    // one of beads or lobules of a trees run: an error, not a panic.
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies/voxels/vessels_10_ged_trees.study.json");
    let study = Study::load(path).unwrap();
    let keys = StudyKeys::default();
    let context = RunContext {
        study: &study,
        geometry: Geometry::Trees,
        keys: &keys,
        blood_trees: Vec::new(),
        bile_trees: Vec::new(),
        perfusion_rtol: 1e-10,
        blood_roots: Vec::new(),
    };
    property_info("pressure", &context).unwrap();
    // The trees hold no voxel and have no zonation.
    for name in ["velocity_w", "pressure_bile", "held_tag", "zonation"] {
        let error = property_info(name, &context).unwrap_err();
        assert!(matches!(error, VoxelError::Store(_)), "{error}");
        assert!(error.to_string().contains(name), "{error}");
    }
}

#[test]
fn a_cell_state_names_its_sbml_species_and_model() {
    // The bile study with cells at 1000 um: the description of `cells.ged` names the SBML
    // species `ged`, its name and its compartment `Vli` (the hepatocytes), the model's id and
    // name and its MIRIAM references, the fields the cells exchange with, and the coupling's
    // split step.
    let dir = scratch("provenance", "cell-state");
    let out = observed_bile_run(&dir, false);
    let info = description(&out, "fields/cells.ged");
    eprintln!("{}", serde_json::to_string_pretty(&info).unwrap());
    assert_eq!(info.kind, ImageKind::CellState);
    assert_eq!(info.units, "mM");
    assert_eq!(info.long_name, "Gd-EOB-DTPA (liver)");
    for text in [
        "species ged (Gd-EOB-DTPA (liver))",
        "the hepatocytes",
        "compartment Vli",
        "SBML model gdeobdtpa_liver_bile (Model for Gd-EOB-DTPA elimination in the liver)",
    ] {
        assert!(
            info.description.contains(text),
            "{text}: {}",
            info.description
        );
    }
    let method = &info.derivation.method;
    for text in [
        "bqbiol:hasTaxon https://identifiers.org/taxonomy:9606",
        "bqbiol:occursIn https://identifiers.org/FMA:7197",
        "its species ged_ext is the amount of the field ged",
        "its species ged_bi is the amount of the field ged_bile",
    ] {
        assert!(method.contains(text), "{text}: {method}");
    }
    assert!(!method.contains('@'), "no creator's address: {method}");
    let inputs: Vec<&str> = info
        .derivation
        .inputs
        .iter()
        .map(|i| i.name.as_str())
        .collect();
    assert_eq!(inputs, ["ged", "ged_bile"]);
    assert_eq!(parameter(&info, "split step").value, 0.5);
    // The study's file gives `rtol`, not `atol`.
    let citation = |name: &str| parameter(&info, name).source.clone().unwrap().citation;
    assert_eq!(citation("relative tolerance"), "the study");
    assert_eq!(
        citation("absolute tolerance"),
        "the default of voxstrata's study contract: the cell solver's absolute tolerance"
    );
}

#[test]
fn a_model_without_annotations_says_nothing_more() {
    // An SBML model with neither MIRIAM references nor an SBO term, its species without a name,
    // one of them an amount: its description has its id alone.
    let sbml = r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="plain" substanceUnits="mole" volumeUnits="litre">
    <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="a" compartment="c" initialAmount="0" hasOnlySubstanceUnits="true"
               boundaryCondition="false" constant="false"/>
      <species id="b" compartment="c" initialConcentration="0" hasOnlySubstanceUnits="false"
               boundaryCondition="false" constant="false"/>
    </listOfSpecies>
  </model>
</sbml>"#;
    let info = ModelInfo::read(sbml).unwrap();
    assert_eq!(info.id.as_deref(), Some("plain"));
    assert_eq!((info.name.as_ref(), info.sbo.as_ref()), (None, None));
    assert!(info.references.is_empty());
    // An amount's image holds its concentration, in the units of one, and says so.
    assert_eq!(info.species["a"].units.as_deref(), Some("mole/litre"));
    assert!(info.species["a"].amount);
    assert!(!info.species["b"].amount);
    let (cells, _) = study_cells();
    let image = cell_state_info(&info, "a", &cells, &StudyKeys::default());
    assert_eq!(image.units, "mole/litre");
    let text = "the image holds its concentration, the amount over the size of its compartment";
    assert!(image.description.contains(text), "{}", image.description);
    assert_eq!(info.species["b"].units.as_deref(), Some("mole/litre"));
    assert_eq!(info.species["b"].name, None);
    assert_eq!(info.species["b"].compartment, "c");
}
