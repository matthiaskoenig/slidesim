//! The record of a run ([`voxel::provenance`]): the build of the engine, the host of a run on the
//! CPU, the input files and their digests, and the record and the input files a run's store
//! holds.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use contracts::{Provenance, Result3Meta, Study};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use voxel::VoxelError;
use voxel::provenance::{
    RESOLVED_STUDY, command_line, engine_record, infrastructure, input_file, vessel_set,
};
use voxel::run::{DeviceChoice, RunOptions, run, run_with};
use voxel::store::RESULT_STORE;
use zarrs::array::Array;
use zarrs::filesystem::FilesystemStore;

mod common;

use common::bile::bile_study;
use common::studies::{scratch, shipped_study};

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
    let args = ["/usr/local/bin/slidesim", "run", "/home/u/a.study.json"]
        .into_iter()
        .chain(["--out=/home/u/out/", "--device", "cpu", "rel/b.json", "/"])
        .map(String::from)
        .collect::<Vec<_>>();
    assert_eq!(
        command_line(&args),
        [
            "slidesim",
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
fn root_attributes(out: &Path) -> (Value, Result3Meta) {
    let file = out.join(RESULT_STORE).join("zarr.json");
    let root: Value = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    let json = root["attributes"]["slidesim"].clone();
    let meta: Result3Meta = serde_json::from_value(json.clone()).unwrap();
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

/// Whether `a` and `b` agree to `rtol` of `b`.
fn close(a: f64, b: f64, rtol: f64) -> bool {
    (a - b).abs() <= rtol * b.abs()
}

/// The record of a run in `out`, as JSON and as read: its paths none of the machine's.
fn record(out: &Path) -> (Value, Provenance) {
    let (json, meta) = root_attributes(out);
    let text = json["provenance"].to_string();
    for directory in ["/home", "/datam2", "/tmp"] {
        assert!(!text.contains(directory), "{directory} in {text}");
    }
    (
        json["provenance"].clone(),
        meta.provenance.expect("a run's record"),
    )
}

#[test]
fn a_run_s_store_holds_its_record_and_inputs() {
    // A CPU run of set 10 with trees at 1000 um over 1 s, started by a command line whose paths
    // the record cuts to their names: the store's record names the study, the scene and the
    // vessel set by their digests, holds the study and the scene as written and the study as
    // loaded under inputs/, the grid, its composition as the store's properties and vessel
    // pieces have it, the run's runtimes and its end.
    let dir = scratch("provenance", "record");
    let study = shipped_study(&dir, "trees", 1000.0, |study| {
        study["time"]["end"] = Value::from(1.0);
        study["time"]["outputs"] = json!([0.0, 1.0]);
    });
    let out = dir.join("out");
    let command = ["/opt/bin/slidesim", "run", &study.display().to_string()].map(String::from);
    let options = RunOptions {
        command: command.to_vec(),
        ..RunOptions::new(DeviceChoice::Cpu, Some(1))
    };
    let summary = run(&study, &out, &options).unwrap();
    let (json, record) = record(&out);
    eprintln!("{}", serde_json::to_string_pretty(&json).unwrap());

    // The inputs: the study and the scene as written, stored by name, with the study as loaded.
    let inputs = out.join(RESULT_STORE).join("inputs");
    let name = study.file_name().unwrap().to_str().unwrap();
    let scene = dir.join("vessels_10_ged_trees.scene.json");
    let simulation = &record.simulation;
    let bytes = std::fs::read(&study).unwrap();
    assert_eq!(simulation.study.name, name);
    assert_eq!(simulation.study.sha256, sha256(&bytes));
    assert_eq!(simulation.study.bytes, bytes.len() as u64);
    assert_eq!(std::fs::read(inputs.join(name)).unwrap(), bytes);
    let stored = format!("inputs/{name}");
    assert_eq!(simulation.study.stored.as_deref(), Some(stored.as_str()));
    let scene_name = "vessels_10_ged_trees.scene.json";
    let stored_scene = format!("inputs/{scene_name}");
    assert_eq!(
        simulation.scene,
        input_file(&scene, Some(&stored_scene)).unwrap()
    );
    assert_eq!(
        std::fs::read(inputs.join(scene_name)).unwrap(),
        std::fs::read(&scene).unwrap()
    );
    assert_eq!(simulation.vessels.name, "Rectangle_quad_10");
    assert_eq!(simulation.vessels.stored, None);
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
    assert_eq!(composition.bead_voxels, 0);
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
    assert_eq!(run.command, ["slidesim", "run", name]);
    assert_eq!((run.threads, run.ranks), (1, 1));
    let ended = run.ended_utc.as_deref().expect("the run's end");
    assert!(run.started_utc.as_str() <= ended, "{run:?}");
    assert_eq!(run.started_utc.len(), "2026-12-09T10:00:00Z".len());
    let runtimes = record.runtimes.as_ref().expect("the run's runtimes");
    assert_eq!(runtimes.phases["transport"], summary.phases.transport);
    assert_eq!(runtimes.phases["total"], summary.phases.total);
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
