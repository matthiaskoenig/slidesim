use std::path::{Path, PathBuf};

use contracts::{
    AxialSpec, Bile, Coefficient, Condition, ContractError, Inflow, MeshSource, MriProtocol, Phase,
    Polygons, Precision, ResultMeta, Scene, Study, Table, TerminalKind, VesselSize, VesselSpec,
    VoxelOptions, VoxelSpec, VoxelTerminals, check_fem, check_maps, check_voxels, grid_dims,
    isotropic_study, level_dims, lobule_voxel_study, runs_on_voxels, voxel_field,
};

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/contracts")
        .join(name)
}

fn study_err(name: &str) -> String {
    Study::load(data(name)).unwrap_err().to_string()
}

#[test]
fn study_round_trip() {
    let text = std::fs::read_to_string(data("study-minimal.json")).unwrap();
    let original: serde_json::Value = serde_json::from_str(&text).unwrap();
    let study: Study = serde_json::from_str(&text).unwrap();
    assert_eq!(serde_json::to_value(&study).unwrap(), original);
    assert_eq!(
        study.fields[0].boundaries[0].condition,
        Condition::Dirichlet { value: 0.1 }
    );
    assert_eq!(
        study.fields[0].boundaries[1].condition,
        Condition::Flux { value: 1.0 }
    );
}

#[test]
fn load_resolves_paths_against_file_directory() {
    let study = Study::load(data("study-minimal.json")).unwrap();
    assert!(study.scene.is_absolute());
    assert!(
        study
            .scene
            .ends_with("testdata/contracts/scene-minimal.json")
    );
    let scene = Scene::load(data("scene-minimal.json")).unwrap();
    let path = scene.mesh.path().unwrap();
    assert!(path.is_absolute());
    assert!(path.ends_with("testdata/contracts/mesh.msh"));
}

#[test]
fn study_version() {
    assert_eq!(
        study_err("study-bad-version.json"),
        "unsupported contract version 'study/2', expected 'study/1'"
    );
}

#[test]
fn scene_version() {
    let e = Scene::load(data("scene-bad-version.json")).unwrap_err();
    assert_eq!(
        e.to_string(),
        "unsupported contract version 'scene/2', expected 'scene/1'"
    );
}

#[test]
fn length_unit() {
    let e = Scene::load(data("scene-bad-unit.json")).unwrap_err();
    assert_eq!(e.to_string(), "unsupported length unit 'mm', expected 'um'");
}

#[test]
fn bad_field_id() {
    assert_eq!(
        study_err("study-bad-field-id.json"),
        "field id 'oxygen-2' must match ^[A-Za-z][A-Za-z0-9_]*$"
    );
}

#[test]
fn negative_diffusion() {
    assert_eq!(
        study_err("study-negative-diffusion.json"),
        "field 'oxygen': diffusion must be > 0, got -1"
    );
}

#[test]
fn bad_outputs() {
    assert_eq!(
        study_err("study-bad-outputs.json"),
        "time.outputs must be strictly increasing, got 1 after 5"
    );
}

/// `time.outputs` is at least one time, strictly increasing from >= 0 to `time.end` (which keeps
/// the times of `result/4` strictly increasing and the run ending at the last output): `load`
/// refuses every other list, naming `time.outputs`, and the schema what it can express.
#[test]
fn outputs_increase_to_the_end() {
    let text = std::fs::read_to_string(data("study-minimal.json")).unwrap();
    let minimal: serde_json::Value = serde_json::from_str(&text).unwrap();
    let schema = jsonschema::validator_for(&contracts::schema_study()).unwrap();
    let with = |outputs: serde_json::Value| {
        let mut doc = minimal.clone();
        doc["time"]["outputs"] = outputs;
        doc
    };
    let load = |doc: &serde_json::Value| Study::from_value(doc.clone(), &data("study.json"));
    for (outputs, message, schema_refuses) in [
        (
            serde_json::json!([]),
            "time.outputs must not be empty: the output times, the last at time.end",
            true,
        ),
        (
            serde_json::json!([0.0, 5.0, 5.0, 10.0]),
            "time.outputs must be strictly increasing, got 5 after 5",
            true,
        ),
        (
            serde_json::json!([0.0, 7.0, 5.0, 10.0]),
            "time.outputs must be strictly increasing, got 5 after 7",
            false,
        ),
        (
            serde_json::json!([0.0, 5.0]),
            "time.outputs must end at time.end 10, got 5",
            false,
        ),
        (
            serde_json::json!([0.0, 5.0, 12.0]),
            "time.outputs must end at time.end 10, got 12",
            false,
        ),
        (
            serde_json::json!([-1.0, 10.0]),
            "time.outputs must be >= 0, got -1",
            true,
        ),
    ] {
        let doc = with(outputs.clone());
        assert_eq!(load(&doc).unwrap_err().to_string(), message, "{outputs}");
        assert_eq!(
            !schema.is_valid(&doc),
            schema_refuses,
            "schema on {outputs}"
        );
    }
    // Required: a study without output times has nothing to show.
    let mut doc = minimal.clone();
    doc["time"].as_object_mut().unwrap().remove("outputs");
    assert!(!schema.is_valid(&doc));
    assert!(load(&doc).unwrap_err().to_string().contains("outputs"));
    // One output time at the end, and a first time after 0, are fine.
    for outputs in [serde_json::json!([10.0]), serde_json::json!([2.5, 10.0])] {
        let doc = with(outputs.clone());
        assert!(load(&doc).is_ok(), "{outputs}");
        assert!(schema.is_valid(&doc), "{outputs}");
    }
}

#[test]
fn negative_decay() {
    assert_eq!(
        study_err("study-negative-decay.json"),
        "field 'oxygen': decay must be >= 0, got -1"
    );
}

#[test]
fn zero_dt() {
    assert_eq!(
        study_err("study-zero-dt.json"),
        "time.dt must be > 0, got 0"
    );
}

#[test]
fn zero_end() {
    assert_eq!(
        study_err("study-zero-end.json"),
        "time.end must be > 0, got 0"
    );
}

#[test]
fn empty_fields() {
    assert_eq!(
        study_err("study-empty-fields.json"),
        "fields must not be empty"
    );
}

#[test]
fn duplicate_field_id() {
    assert_eq!(
        study_err("study-duplicate-field.json"),
        "duplicate field id 'oxygen'"
    );
}

#[test]
fn duplicate_boundary_tag() {
    assert_eq!(
        study_err("study-duplicate-tag.json"),
        "field 'oxygen': duplicate boundary tag 'inlet'"
    );
}

#[test]
fn unknown_keys_are_rejected() {
    let e = study_err("study-unknown-key.json");
    assert!(
        e.contains("study-unknown-key.json") && e.contains("bogus"),
        "{e}"
    );
}

#[test]
fn io_error_names_path() {
    let e = Study::load(data("missing.json")).unwrap_err();
    assert!(e.to_string().contains("missing.json"));
}

#[test]
fn schemas_are_current() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas");
    for (name, schema) in [
        ("scene-1.schema.json", contracts::schema_scene()),
        ("polygons-1.schema.json", contracts::schema_polygons()),
        ("study-1.schema.json", contracts::schema_study()),
        ("result-4.schema.json", contracts::schema_result()),
        ("result-4-run.schema.json", contracts::schema_run()),
        ("summary.schema.json", contracts::schema_summary()),
        ("result-5.schema.json", contracts::schema_result_voxel()),
        ("image-info.schema.json", contracts::schema_image_info()),
        (
            "voxel-summary-2.schema.json",
            contracts::schema_voxel_summary(),
        ),
    ] {
        let text = std::fs::read_to_string(dir.join(name)).unwrap_or_default();
        let on_disk: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
        assert_eq!(
            on_disk, schema,
            "schemas/{name} is stale, run `cargo run -p contracts --example write-schemas`"
        );
    }
}

/// A `voxel-summary/2` of a run of one field on the CPU in `phases` with the cells `cells` and the
/// observation `observation`.
fn voxel_summary(
    phases: contracts::VoxelPhases,
    cells: Option<contracts::VoxelCellsSummary>,
    observation: Option<contracts::VoxelObservationSummary>,
) -> contracts::VoxelSummary {
    contracts::VoxelSummary {
        version: contracts::VOXEL_SUMMARY_VERSION.into(),
        device: contracts::DeviceSummary {
            requested: contracts::DeviceChoice::Cpu,
            used: contracts::VoxelDevice::Cpu,
            precision: Precision::Double,
        },
        threads: contracts::ThreadsSummary {
            count: 4,
            source: contracts::ThreadsSource::Cli,
        },
        grid: contracts::GridMeta {
            min_um: [0.0; 3],
            voxel_um: 1000.0,
            dims: [100, 100, 20],
        },
        perfusion: contracts::VoxelPerfusionSummary {
            terminals: Some(VoxelTerminals::Beads),
            nodes: 0,
            roots: Vec::new(),
            held: Vec::new(),
            terminal_flows: Vec::new(),
            iterations: 10,
            well_links: None,
            residual: 1e-11,
            imbalance: 1e-12,
            imbalance_tolerance: 1e-10,
            bile: None,
            fluid: None,
        },
        transport: vec![contracts::VoxelTransportSummary {
            field: "ged".into(),
            phase: contracts::Phase::Blood,
            dt: 0.25,
            diffusion: None,
            steps: 20,
            depth: 3,
            well_links: Some(contracts::VoxelWellLinks::Table),
            order: contracts::VoxelSweepOrder::TreesApart,
            courant: 0.5,
            residual: 1e-14,
            timings: contracts::VoxelTransportTimings {
                plan: 0.1,
                steps: 0.2,
                output: 0.01,
            },
        }],
        cells,
        observation,
        phases,
        mapping: None,
    }
}

/// `voxel-summary/2` names the way a run on a CUDA device came by the well links, `table` (their
/// compact table) or `bins` (the balls' bins walked), for the sweep of each field and for the
/// blood's and the bile's perfusion solves: a summary with either validates and reads back, its
/// version exactly `voxel-summary/2`; the ways of `voxel-summary/1`, `stored` and `walked`, are
/// refused by the schema and by the reader, as is the version `voxel-summary/1`.
#[test]
fn a_voxel_summary_2_names_the_way_to_the_well_links() {
    assert_eq!(contracts::VOXEL_SUMMARY_VERSION, "voxel-summary/2");
    let schema = contracts::schema_voxel_summary();
    assert_eq!(
        schema["properties"]["version"]["const"], "voxel-summary/2",
        "{schema}"
    );
    let validator = jsonschema::validator_for(&schema).unwrap();
    let phases = contracts::VoxelPhases {
        setup: 0.5,
        perfusion: 1.0,
        bile: 0.0,
        transport: 2.0,
        cells: 0.0,
        observation: 0.0,
        output: 0.25,
        total: 3.75,
    };
    for (way, name) in [
        (contracts::VoxelWellLinks::Table, "table"),
        (contracts::VoxelWellLinks::Bins, "bins"),
    ] {
        let mut summary = voxel_summary(phases, None, None);
        summary.transport[0].well_links = Some(way);
        summary.perfusion.well_links = Some(way);
        summary.perfusion.bile = Some(contracts::VoxelBileSummary {
            iterations: 9,
            well_links: Some(way),
            residual: 5e-14,
            imbalance: 4e-11,
            imbalance_tolerance: 1e-10,
            secretion_um3_per_s: 9.0e8,
            dry_tissue_um3: 0.0,
            highest_pressure_pa: 2000.0,
            terminal_flows: Vec::new(),
        });
        let doc = serde_json::to_value(&summary).unwrap();
        assert_eq!(doc["transport"][0]["well_links"], name);
        assert_eq!(doc["perfusion"]["well_links"], name);
        assert_eq!(doc["perfusion"]["bile"]["well_links"], name);
        let errors: Vec<String> = validator.iter_errors(&doc).map(|e| e.to_string()).collect();
        assert!(errors.is_empty(), "{errors:?}\n{doc}");
        let read: contracts::VoxelSummary = serde_json::from_value(doc).unwrap();
        assert_eq!(read, summary);
    }
    let doc = serde_json::to_value(voxel_summary(phases, None, None)).unwrap();
    assert_eq!(doc["perfusion"]["well_links"], serde_json::Value::Null);
    for old in ["stored", "walked"] {
        for at in ["transport", "perfusion"] {
            let mut doc = doc.clone();
            match at {
                "transport" => doc["transport"][0]["well_links"] = old.into(),
                _ => doc["perfusion"]["well_links"] = old.into(),
            }
            assert!(!validator.is_valid(&doc), "the way '{old}' of the {at}");
            assert!(
                serde_json::from_value::<contracts::VoxelSummary>(doc).is_err(),
                "the way '{old}' of the {at} read"
            );
        }
    }

    let mut doc = doc;
    doc["version"] = "voxel-summary/1".into();
    assert!(!validator.is_valid(&doc), "the version voxel-summary/1");
}

/// The schema of `voxel-summary/2` has the cells of a run, `null` without them, every key of
/// theirs required, and the wall time of the phase `cells`, required: a summary with cells and
/// one without validate, one without the phase does not.
#[test]
fn the_voxel_summary_schema_has_the_cells() {
    let schema = contracts::schema_voxel_summary();
    let required = |def: &serde_json::Value| -> Vec<String> {
        serde_json::from_value(def["required"].clone()).unwrap()
    };
    assert_eq!(
        schema["properties"]["cells"]["anyOf"],
        serde_json::json!([{"$ref": "#/$defs/VoxelCellsSummary"}, {"type": "null"}]),
        "{schema}"
    );
    let defs = &schema["$defs"];
    assert!(required(&defs["VoxelPhases"]).contains(&"cells".to_string()));
    assert_eq!(
        required(&defs["VoxelCellsSummary"]),
        [
            "model",
            "links",
            "states",
            "laws",
            "split_step",
            "split_steps",
            "rtol",
            "atol",
            "steps_accepted",
            "steps_rejected",
            "projection",
            "timings"
        ]
    );
    assert_eq!(required(&defs["VoxelCellsTimings"]), ["setup", "steps"]);
    assert_eq!(
        required(&defs["VoxelCellLink"]),
        ["field", "species", "phase", "closes"]
    );
    for def in ["VoxelCellsSummary", "VoxelCellsTimings", "VoxelCellLink"] {
        assert_eq!(defs[def]["additionalProperties"], false, "{def}");
    }

    let validator = jsonschema::validator_for(&schema).unwrap();
    let phases = contracts::VoxelPhases {
        setup: 0.5,
        perfusion: 1.0,
        bile: 0.0,
        transport: 2.0,
        cells: 3.0,
        observation: 0.5,
        output: 0.25,
        total: 7.5,
    };
    let cells = contracts::VoxelCellsSummary {
        model: "../../models/gdeobdtpa_liver.xml".into(),
        links: vec![contracts::VoxelCellLink {
            field: "ged".into(),
            species: "ged_ext".into(),
            phase: contracts::Phase::Blood,
            closes: true,
        }],
        states: vec!["ged".into(), "ged_lumen".into(), "ged_bi".into()],
        laws: vec![
            vec!["ged_ext".into(), "ged".into(), "ged_lumen".into()],
            vec!["ged_bi".into()],
        ],
        split_step: 5.0,
        split_steps: 12,
        rtol: 1e-6,
        atol: 1e-9,
        steps_accepted: 1000,
        steps_rejected: 3,
        projection: 1e-9,
        timings: contracts::VoxelCellsTimings {
            setup: 1.5,
            steps: 1.5,
        },
    };
    for summary in [
        voxel_summary(phases, Some(cells), None),
        voxel_summary(phases, None, None),
    ] {
        let doc = serde_json::to_value(&summary).unwrap();
        let errors: Vec<String> = validator.iter_errors(&doc).map(|e| e.to_string()).collect();
        assert!(errors.is_empty(), "{errors:?}\n{doc}");
        let read: contracts::VoxelSummary = serde_json::from_value(doc).unwrap();
        assert_eq!(read, summary);
    }
    let mut doc = serde_json::to_value(voxel_summary(phases, None, None)).unwrap();
    assert_eq!(doc["cells"], serde_json::Value::Null);
    doc["phases"].as_object_mut().unwrap().remove("cells");
    assert!(
        !validator.is_valid(&doc),
        "a summary without the phase of the cells"
    );
}

/// A `voxel-summary/2` of a run of the SPT model with two links of the blood, S_ext to S (which
/// closes the law S_ext + S + P + P_ext) and P_ext to P (which does not), and a link of the bile in
/// no law: it validates against the schema and reads back as it was written; the version is
/// `voxel-summary/2`, and a summary of the version before, with the cells' one `field`, is
/// refused.
#[test]
fn a_voxel_summary_2_round_trips_with_its_links() {
    assert_eq!(contracts::VOXEL_SUMMARY_VERSION, "voxel-summary/2");
    let schema = contracts::schema_voxel_summary();
    assert_eq!(
        schema["properties"]["version"]["const"],
        serde_json::json!("voxel-summary/2")
    );
    let validator = jsonschema::validator_for(&schema).unwrap();
    let phases = contracts::VoxelPhases {
        setup: 0.5,
        perfusion: 1.0,
        bile: 0.5,
        transport: 2.0,
        cells: 3.0,
        observation: 0.0,
        output: 0.25,
        total: 7.25,
    };
    let link = |field: &str, species: &str, phase, closes| contracts::VoxelCellLink {
        field: field.into(),
        species: species.into(),
        phase,
        closes,
    };
    let cells = contracts::VoxelCellsSummary {
        model: "../../models/spt_liver_cell.xml".into(),
        links: vec![
            link("S", "S_ext", contracts::Phase::Blood, true),
            link("P", "P_ext", contracts::Phase::Blood, false),
            link("B", "B_bi", contracts::Phase::Bile, false),
        ],
        states: vec![
            "tsim".into(),
            "necrosis".into(),
            "S".into(),
            "P".into(),
            "T".into(),
        ],
        laws: vec![vec!["S_ext".into(), "P_ext".into(), "S".into(), "P".into()]],
        split_step: 5.0,
        split_steps: 120,
        rtol: 1e-6,
        atol: 1e-9,
        steps_accepted: 5000,
        steps_rejected: 2,
        projection: 1e-12,
        timings: contracts::VoxelCellsTimings {
            setup: 1.5,
            steps: 1.5,
        },
    };
    let summary = voxel_summary(phases, Some(cells), None);
    let text = serde_json::to_string_pretty(&summary).unwrap();
    let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
    let errors: Vec<String> = validator.iter_errors(&doc).map(|e| e.to_string()).collect();
    assert!(errors.is_empty(), "{errors:?}\n{doc}");
    assert_eq!(doc["version"], "voxel-summary/2");
    assert_eq!(
        doc["cells"]["links"][1],
        serde_json::json!({"field": "P", "species": "P_ext", "phase": "blood", "closes": false})
    );
    let read: contracts::VoxelSummary = serde_json::from_str(&text).unwrap();
    assert_eq!(read, summary);
    // The cells of `voxel-summary/1`: one field of the blood and one of the bile, one law.
    let mut old = doc.clone();
    old["version"] = serde_json::json!("voxel-summary/1");
    assert!(!validator.is_valid(&old), "the version before");
    let cells = old["cells"].as_object_mut().unwrap();
    cells.remove("links");
    cells.remove("laws");
    cells.insert("field".into(), serde_json::json!("S"));
    cells.insert("species".into(), serde_json::json!("S_ext"));
    cells.insert("law".into(), serde_json::json!(["S_ext", "S"]));
    old["version"] = serde_json::json!("voxel-summary/2");
    assert!(!validator.is_valid(&old), "the cells of the version before");
    assert!(serde_json::from_value::<contracts::VoxelSummary>(old).is_err());
}

/// The schema of `voxel-summary/2` has the bile's solve and the fluid balance of a run with the
/// bile phase, each `null` without it, every key of theirs required, the phase of each field's
/// transport and the wall time of the bile's solve, required: a summary with the bile and one
/// without validate and read back, one without the phase `bile` or a field's `phase` does not.
#[test]
fn the_voxel_summary_schema_has_the_bile_and_the_fluid_balance() {
    let schema = contracts::schema_voxel_summary();
    let required = |def: &serde_json::Value| -> Vec<String> {
        serde_json::from_value(def["required"].clone()).unwrap()
    };
    let defs = &schema["$defs"];
    for (key, def) in [("bile", "VoxelBileSummary"), ("fluid", "VoxelFluidBalance")] {
        assert_eq!(
            defs["VoxelPerfusionSummary"]["properties"][key]["anyOf"],
            serde_json::json!([{"$ref": format!("#/$defs/{def}")}, {"type": "null"}]),
            "{schema}"
        );
        assert_eq!(defs[def]["additionalProperties"], false, "{def}");
    }
    assert!(required(&defs["VoxelPhases"]).contains(&"bile".to_string()));
    assert!(required(&defs["VoxelTransportSummary"]).contains(&"phase".to_string()));
    assert_eq!(
        required(&defs["VoxelBileSummary"]),
        [
            "iterations",
            "residual",
            "imbalance",
            "imbalance_tolerance",
            "secretion_um3_per_s",
            "dry_tissue_um3",
            "highest_pressure_pa",
            "terminal_flows"
        ]
    );
    assert_eq!(
        required(&defs["VoxelFluidBalance"]),
        [
            "inflow_um3_per_s",
            "venous_um3_per_s",
            "biliary_um3_per_s",
            "secretion_um3_per_s",
            "residual",
            "tolerance"
        ]
    );
    assert_eq!(
        required(&defs["BileTerminalFlow"]),
        ["row", "at_um", "flow_um3_per_s"]
    );

    let validator = jsonschema::validator_for(&schema).unwrap();
    let phases = contracts::VoxelPhases {
        setup: 0.5,
        perfusion: 1.0,
        bile: 0.5,
        transport: 2.0,
        cells: 0.0,
        observation: 0.0,
        output: 0.25,
        total: 4.25,
    };
    let mut with_bile = voxel_summary(phases, None, None);
    with_bile.perfusion.bile = Some(contracts::VoxelBileSummary {
        iterations: 9,
        well_links: None,
        residual: 5e-14,
        imbalance: 4e-11,
        imbalance_tolerance: 1e-10,
        secretion_um3_per_s: 9.0e8,
        dry_tissue_um3: 0.0,
        highest_pressure_pa: 2000.0,
        terminal_flows: vec![contracts::BileTerminalFlow {
            row: 3,
            at_um: [1.0, 2.0, 3.0],
            flow_um3_per_s: -9.0e8,
        }],
    });
    with_bile.perfusion.fluid = Some(contracts::VoxelFluidBalance {
        inflow_um3_per_s: 3.0e12,
        venous_um3_per_s: 3.0e12 - 9.0e8,
        biliary_um3_per_s: 9.0e8,
        secretion_um3_per_s: 9.0e8,
        residual: -6e-10,
        tolerance: 4.2e-9,
    });
    with_bile.transport[0].phase = contracts::Phase::Bile;
    for summary in [with_bile, voxel_summary(phases, None, None)] {
        let doc = serde_json::to_value(&summary).unwrap();
        let errors: Vec<String> = validator.iter_errors(&doc).map(|e| e.to_string()).collect();
        assert!(errors.is_empty(), "{errors:?}\n{doc}");
        let read: contracts::VoxelSummary = serde_json::from_value(doc).unwrap();
        assert_eq!(read, summary);
    }
    let doc = serde_json::to_value(voxel_summary(phases, None, None)).unwrap();
    assert_eq!(doc["perfusion"]["bile"], serde_json::Value::Null);
    assert_eq!(doc["perfusion"]["fluid"], serde_json::Value::Null);
    assert_eq!(doc["transport"][0]["phase"], "blood");
    let mut without = doc.clone();
    without["phases"].as_object_mut().unwrap().remove("bile");
    assert!(
        !validator.is_valid(&without),
        "a summary without the bile's phase"
    );
    let mut without = doc;
    without["transport"][0]
        .as_object_mut()
        .unwrap()
        .remove("phase");
    assert!(
        !validator.is_valid(&without),
        "a transport without its phase"
    );
}

/// The schema of `voxel-summary/2` has the observation of a run, `null` without regions, MRI or
/// CT, every key of its required but the MRI's level (`null` without MRI), and the wall time of
/// the phase `observation`, required: a summary with an observation and one without validate,
/// one without the phase does not.
#[test]
fn the_voxel_summary_schema_has_the_observation() {
    let schema = contracts::schema_voxel_summary();
    let required = |def: &serde_json::Value| -> Vec<String> {
        serde_json::from_value(def["required"].clone()).unwrap()
    };
    assert_eq!(
        schema["properties"]["observation"]["anyOf"],
        serde_json::json!([{"$ref": "#/$defs/VoxelObservationSummary"}, {"type": "null"}]),
        "{schema}"
    );
    let defs = &schema["$defs"];
    assert!(required(&defs["VoxelPhases"]).contains(&"observation".to_string()));
    assert_eq!(
        required(&defs["VoxelObservationSummary"]),
        ["regions", "lumen", "timings"]
    );
    assert_eq!(required(&defs["VoxelLumenPhases"]), ["blood"]);
    assert_eq!(
        required(&defs["VoxelLumenCounts"]),
        ["reached", "unreached"]
    );
    assert_eq!(
        defs["VoxelObservationSummary"]["properties"]["mri_level"]["type"],
        serde_json::json!(["integer", "null"])
    );
    assert_eq!(
        required(&defs["VoxelObservationTimings"]),
        ["curves", "volumes"]
    );
    for def in [
        "VoxelObservationSummary",
        "VoxelObservationTimings",
        "VoxelLumenPhases",
        "VoxelLumenCounts",
    ] {
        assert_eq!(defs[def]["additionalProperties"], false, "{def}");
    }

    let validator = jsonschema::validator_for(&schema).unwrap();
    let phases = contracts::VoxelPhases {
        setup: 0.5,
        perfusion: 1.0,
        bile: 0.0,
        transport: 2.0,
        cells: 0.0,
        observation: 0.75,
        output: 0.25,
        total: 4.5,
    };
    let observation = contracts::VoxelObservationSummary {
        regions: vec!["all".into(), "left".into()],
        mri_level: Some(1),
        lumen: contracts::VoxelLumenPhases {
            blood: contracts::VoxelLumenCounts {
                reached: 1200,
                unreached: 3,
            },
            bile: Some(contracts::VoxelLumenCounts {
                reached: 40,
                unreached: 0,
            }),
        },
        timings: contracts::VoxelObservationTimings {
            curves: 0.5,
            volumes: 0.25,
        },
    };
    // Without MRI and without a field of the bile phase: no bile's map.
    let without_mri = contracts::VoxelObservationSummary {
        mri_level: None,
        lumen: contracts::VoxelLumenPhases {
            bile: None,
            ..observation.lumen
        },
        ..observation.clone()
    };
    for summary in [
        voxel_summary(phases, None, Some(observation)),
        voxel_summary(phases, None, Some(without_mri)),
        voxel_summary(phases, None, None),
    ] {
        let doc = serde_json::to_value(&summary).unwrap();
        let errors: Vec<String> = validator.iter_errors(&doc).map(|e| e.to_string()).collect();
        assert!(errors.is_empty(), "{errors:?}\n{doc}");
        let read: contracts::VoxelSummary = serde_json::from_value(doc).unwrap();
        assert_eq!(read, summary);
    }
    let mut doc = serde_json::to_value(voxel_summary(phases, None, None)).unwrap();
    assert_eq!(doc["observation"], serde_json::Value::Null);
    doc["phases"].as_object_mut().unwrap().remove("observation");
    assert!(
        !validator.is_valid(&doc),
        "a summary without the phase of the observation"
    );
}

/// The root attributes of `result/5` take the level of the MRI volume in `fields/mri`, `null`
/// without MRI: the schema validates both; a level without the image `mri`, or above the coarsest
/// level of the grid, is refused naming the key.
#[test]
fn result_voxel_meta_takes_the_mri_level() {
    let meta = |fields: &[&str], mri_level: Option<u32>| contracts::VoxelResultMeta {
        contract: contracts::RESULT_VOXEL_CONTRACT.into(),
        grid: contracts::GridMeta {
            min_um: [0.0; 3],
            voxel_um: 400.0,
            dims: [250, 250, 50],
        },
        times: vec![0.0, 60.0],
        fields: fields.iter().map(|f| f.to_string()).collect(),
        properties: vec!["pressure".into()],
        mri_level,
        provenance: None,
    };
    let schema = contracts::schema_result_voxel();
    assert_eq!(
        schema["properties"]["mri_level"]["type"],
        serde_json::json!(["integer", "null"]),
        "{schema}"
    );
    let validator = jsonschema::validator_for(&schema).unwrap();
    // Set 10 at 400 um has the levels 0 to 2.
    for m in [
        meta(&["ged", "cells.ged", "mri", "ct"], Some(2)),
        meta(&["ged", "mri"], Some(0)),
        meta(&["ged"], None),
    ] {
        m.check().unwrap();
        let doc = serde_json::to_value(&m).unwrap();
        assert!(validator.is_valid(&doc), "{doc}");
        assert_eq!(doc["mri_level"], serde_json::json!(m.mri_level));
        let read: contracts::VoxelResultMeta = serde_json::from_value(doc).unwrap();
        assert_eq!(read, m);
    }
    let e = meta(&["ged"], Some(0)).check().unwrap_err().to_string();
    assert!(
        e.contains("mri_level") && e.contains("no image 'mri'"),
        "{e}"
    );
    let e = meta(&["ged", "mri"], Some(3))
        .check()
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("mri_level 3") && e.contains("coarsest level 2"),
        "{e}"
    );
    // An image `mri` names its level: without one a reader cannot tell the MRI volume.
    let e = meta(&["ged", "mri"], None).check().unwrap_err().to_string();
    assert!(
        e.contains("'mri'") && e.contains("without an mri_level"),
        "{e}"
    );
}

/// The schema of `summary.json` has the partition of the run: the partitioner and the imbalance
/// of the owned rows and of the halo, each a ratio of at least 1 or `null`.
#[test]
fn summary_schema_covers_partition() {
    let schema = contracts::schema_summary();
    assert!(
        schema["required"]
            .as_array()
            .unwrap()
            .contains(&"partition".into()),
        "{schema}"
    );
    let defs = &schema["$defs"];
    let partition = &defs["PartitionSummary"];
    assert_eq!(
        partition["required"],
        serde_json::json!(["partitioner", "imbalance"]),
        "{partition}"
    );
    let imbalance = &defs["ImbalanceSummary"];
    for key in ["owned_vertices", "halo"] {
        let ratio = &imbalance["properties"][key];
        assert_eq!(ratio["minimum"], 1.0, "{ratio}");
        assert_eq!(
            ratio["type"],
            serde_json::json!(["number", "null"]),
            "{ratio}"
        );
    }
    assert_eq!(imbalance["additionalProperties"], false, "{imbalance}");
}

/// The schema of `summary.json` has the threads of the run: their count and where it came from,
/// one of `cli`, `env` and `default`, both required.
#[test]
fn summary_schema_covers_threads() {
    let schema = contracts::schema_summary();
    assert!(
        schema["required"]
            .as_array()
            .unwrap()
            .contains(&"threads".into()),
        "{schema}"
    );
    let defs = &schema["$defs"];
    let threads = &defs["ThreadsSummary"];
    assert_eq!(
        threads["required"],
        serde_json::json!(["count", "source"]),
        "{threads}"
    );
    assert_eq!(threads["additionalProperties"], false, "{threads}");
    let source = &defs["ThreadsSource"];
    assert_eq!(
        source["enum"],
        serde_json::json!(["cli", "env", "default"]),
        "{source}"
    );
}

/// The schema of `summary.json` has, per field, the builds of the multigrid preconditioner by
/// their reason: an object of the four counts, each required, nothing else.
#[test]
fn summary_schema_covers_preconditioner_builds() {
    let schema = contracts::schema_summary();
    let defs = &schema["$defs"];
    let field = &defs["FieldSummary"];
    assert!(
        field["required"]
            .as_array()
            .unwrap()
            .contains(&"preconditioner_builds".into()),
        "{field}"
    );
    let reference = field["properties"]["preconditioner_builds"]["$ref"]
        .as_str()
        .unwrap_or_else(|| panic!("no preconditioner_builds in {field}"));
    let builds = &defs[reference.trim_start_matches("#/$defs/")];
    let mut required: Vec<&str> = builds["required"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    required.sort_unstable();
    assert_eq!(
        required,
        ["initial", "out_of_range", "repeated_shift", "sink"],
        "{builds}"
    );
    assert_eq!(builds["additionalProperties"], false, "{builds}");
    for key in required {
        assert_eq!(builds["properties"][key]["type"], "integer", "{builds}");
    }
}

#[test]
fn boundary_needs_exactly_one_condition() {
    for f in ["study-both-conditions.json", "study-no-condition.json"] {
        let e = study_err(f);
        assert!(
            e.contains("boundary 'inlet': exactly one of 'dirichlet' and 'flux' is required"),
            "{f}: {e}"
        );
    }
}

#[test]
fn bad_dimension() {
    let e = Scene::load(data("scene-bad-dimension.json")).unwrap_err();
    assert_eq!(e.to_string(), "dimension must be 2 or 3, got 4");
}

fn schema_accepts(schema: serde_json::Value, file: &str) -> bool {
    let text = std::fs::read_to_string(data(file)).unwrap();
    let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
    jsonschema::validator_for(&schema).unwrap().is_valid(&doc)
}

#[test]
fn schemas_match_load() {
    assert!(schema_accepts(
        contracts::schema_study(),
        "study-minimal.json"
    ));
    assert!(schema_accepts(
        contracts::schema_scene(),
        "scene-minimal.json"
    ));
    assert!(schema_accepts(
        contracts::schema_study(),
        "study-perfusion.json"
    ));
    assert!(schema_accepts(contracts::schema_scene(), "scene-maps.json"));
    for f in ["scene-lobules.json", "scene-polygons.json"] {
        assert!(schema_accepts(contracts::schema_scene(), f), "{f}");
    }
    assert!(schema_accepts(
        contracts::schema_polygons(),
        "polygons-minimal.geojson"
    ));
    for f in [
        "polygons-bad-kind.geojson",
        "polygons-bad-value.geojson",
        "scene-lobules-bad-jitter.json",
        "scene-lobules-bad-radius.json",
        "scene-lobules-bad-rings.json",
    ] {
        let schema = if f.starts_with("polygons") {
            contracts::schema_polygons()
        } else {
            contracts::schema_scene()
        };
        assert!(!schema_accepts(schema, f), "schema accepts {f}");
    }
    // Strictly increasing table values and unique tags are checked by `load` only.
    for f in [
        "study-table-negative-diffusion.json",
        "study-perfusion-no-boundary.json",
        "study-bad-version.json",
        "study-both-conditions.json",
        "study-no-condition.json",
        "study-empty-fields.json",
        "study-zero-diffusion.json",
        "study-negative-diffusion.json",
        "study-negative-decay.json",
        "study-zero-dt.json",
        "study-zero-end.json",
        "study-unknown-key.json",
        "study-bad-field-id.json",
    ] {
        assert!(
            !schema_accepts(contracts::schema_study(), f),
            "schema accepts {f}"
        );
        assert!(Study::load(data(f)).is_err(), "load accepts {f}");
    }
    for f in ["scene-bad-version.json", "scene-bad-dimension.json"] {
        assert!(
            !schema_accepts(contracts::schema_scene(), f),
            "schema accepts {f}"
        );
        assert!(Scene::load(data(f)).is_err(), "load accepts {f}");
    }
}

/// The files of the example studies whose names `keep` accepts, sorted: every file under
/// `testdata/studies` at any depth, but those of `m2_real_slide` and `m3_real_slide` (their scenes
/// are written from slides outside the repository) and the inside of the zarr stores of the maps.
fn example_files(keep: impl Fn(&str) -> bool) -> Vec<PathBuf> {
    fn walk(dir: &Path, keep: &dyn Fn(&str) -> bool, found: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_str().unwrap();
            if path.is_dir() {
                if !name.ends_with("_real_slide") && !name.ends_with(".zarr") {
                    walk(&path, keep, found);
                }
            } else if keep(name) {
                found.push(path);
            }
        }
    }
    let mut found = Vec::new();
    walk(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies"),
        &keep,
        &mut found,
    );
    found.sort();
    found
}

/// The studies of `testdata/studies` (`study.json` and `<variant>.study.json` at any depth, run
/// end to end by the `voxstrata` tests; `m2_real_slide` and `m3_real_slide` have a test of their
/// own) are valid: by the schemas, and by `Study::load` and `Scene::load`, which resolve the scene
/// and the mesh.
#[test]
fn example_studies_are_valid() {
    let validates = |schema: serde_json::Value, path: &Path| {
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        jsonschema::validator_for(&schema).unwrap().is_valid(&doc)
    };
    let studies = example_files(|name| name == "study.json" || name.ends_with(".study.json"));
    assert!(
        studies
            .iter()
            .any(|p| p.ends_with("slide_fields/281mg_m1/spt.study.json")),
        "{studies:?}"
    );
    for study_path in studies {
        let study = study_path.display();
        assert!(validates(contracts::schema_study(), &study_path), "{study}");
        let loaded = Study::load(&study_path).unwrap();
        assert!(
            validates(contracts::schema_scene(), &loaded.scene),
            "{study}"
        );
        let scene = Scene::load(&loaded.scene).unwrap();
        // The file of the mesh or the polygons, or the directory of the vessel trees; a
        // lobule source has none.
        if let Some(path) = scene.mesh.path() {
            let there = match &scene.mesh {
                MeshSource::Vessels(_) | MeshSource::Voxels(_) => path.join("graphs").is_dir(),
                _ => path.is_file(),
            };
            assert!(there, "{}", path.display());
        }
        check_maps(&loaded, &scene).unwrap();
    }
}

/// Every scene of the example studies (`scene.json` and `<name>.scene.json` at any depth under
/// `testdata/studies`, the real slides' aside) is valid by the schema and loads, those which no
/// study names among them (the slab of part A, `lobules3d/slab.scene.json`, and that of the
/// browser demo, `lobules3d/slab_h75.scene.json`).
#[test]
fn example_scenes_are_valid() {
    let schema = jsonschema::validator_for(&contracts::schema_scene()).unwrap();
    let scenes = example_files(|name| name == "scene.json" || name.ends_with(".scene.json"));
    for expected in [
        "lobules3d/slab.scene.json",
        "lobules3d/slab_h75.scene.json",
        "slide_fields/281mg_m1/scene.json",
    ] {
        assert!(scenes.iter().any(|p| p.ends_with(expected)), "{scenes:?}");
    }
    for path in scenes {
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!(schema.is_valid(&doc), "{}", path.display());
        Scene::load(&path).unwrap();
    }
}

/// The scenes of the 3D examples are the scenes part A measured
/// (`docs/results/2026-11-lobule-3d-meshing.md`): one plan, `lobule_radius_um` 300, vessels of 30
/// and 25 um, `jitter` 0.1, `wall_um` 20, `interior_um` 50, planes every 300 um, at the rings and
/// height of each example (the meshes of 251,069, 1,810,594, 130,505 and 63,974 tetrahedra), and
/// the seven lobules at the slab's height of 150 um, the mesh of `perfusion.study.json` (451,779
/// tetrahedra, which a run takes in 24 GB: `docs/results/2026-12-lobule-3d-examples.md`), and the
/// default slab of the browser demo at half its height, 75 um (32,035 tetrahedra, whose run with
/// the demo's two fields fits in 2 GiB of memory: `wasm/host/tests/lobule3d.rs`).
#[test]
fn lobule_3d_example_scenes_are_those_measured() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/lobules3d");
    for (name, rings, height) in [
        ("lobule.scene.json", 0, 600.0),
        ("lobules7.scene.json", 1, 600.0),
        ("viewer.scene.json", 0, 300.0),
        ("slab.scene.json", 0, 150.0),
        ("lobules7_h150.scene.json", 1, 150.0),
        ("slab_h75.scene.json", 0, 75.0),
    ] {
        let expected = serde_json::json!({
            "version": "scene/1",
            "dimension": 3,
            "units": {"length": "um"},
            "mesh": {
                "format": "lobules",
                "lobule_radius_um": 300.0,
                "rings": rings,
                "jitter": 0.1,
                "seed": 0,
                "centre": {"radius_um": 30.0, "tag": "central_wall"},
                "corner": {"radius_um": 25.0, "tag": "portal_wall"},
                "outer_tag": "field_cut",
                "area_tag": "tissue",
                "size": {"wall_um": 20.0, "interior_um": 50.0},
                "zonation": {"map": "zonation"},
                "axial": {"height_um": height, "spacing_um": 300.0}
            }
        });
        let found: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join(name)).unwrap()).unwrap();
        assert_eq!(found, expected, "{name}");
    }
}

/// The studies of the end-to-end runs on a real slide (`testdata/studies/m2_real_slide`,
/// `<name>.study.json`, and `testdata/studies/m3_real_slide/spt.study.json`) are valid by the
/// schema. Their scenes are written from slides outside the repository (by
/// `scripts/e2e/m2_real_slide.sh`, and as `docs/results/2026-11-m3-performance.md` describes), so
/// they are not loaded here.
#[test]
fn real_slide_studies_are_valid() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies/m3_real_slide/spt.study.json");
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let schema = jsonschema::validator_for(&contracts::schema_study()).unwrap();
    assert!(schema.is_valid(&doc), "m3_real_slide/spt.study.json");
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/m2_real_slide");
    let schema = jsonschema::validator_for(&contracts::schema_study()).unwrap();
    let mut names = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap().to_owned();
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!(schema.is_valid(&doc), "{name}");
        names.push(name);
    }
    names.sort();
    assert_eq!(
        names,
        [
            "baseline.study.json",
            "calibrated.study.json",
            "radial10.study.json",
            "whole_blood.study.json"
        ]
    );
}

#[test]
fn scene_maps_load_and_resolve() {
    let scene = Scene::load(data("scene-maps.json")).unwrap();
    assert_eq!(scene.maps.len(), 1);
    let m = &scene.maps[0];
    assert_eq!(m.id, "zonation");
    assert!(m.path.is_absolute());
    assert!(m.path.ends_with("testdata/contracts/maps/zonation.tif"));
    assert_eq!(m.um_per_px, 1.5);
    assert_eq!(m.no_value, Some(-1.0));
}

#[test]
fn study_perfusion_round_trip() {
    let study = Study::load(data("study-perfusion.json")).unwrap();
    assert_eq!(
        study.fields[0].diffusion,
        Coefficient::Table(Table {
            map: "zonation".into(),
            points: vec![[0.0, 500.0], [1.0, 900.0]]
        })
    );
    assert_eq!(study.fields[0].porosity, Coefficient::Constant(0.15));
    assert!(study.fields[0].advection);
    let p = study.perfusion.as_ref().unwrap();
    assert_eq!(p.viscosity, 0.0024);
    assert_eq!(p.direction.as_ref().unwrap().g0, 0.00043);
    assert_eq!(p.boundaries.len(), 2);
    let back: Study = serde_json::from_value(serde_json::to_value(&study).unwrap()).unwrap();
    assert_eq!(back, study);
    let reloaded =
        Study::from_value(serde_json::to_value(&study).unwrap(), &data("x.json")).unwrap();
    assert_eq!(reloaded.perfusion, study.perfusion);
}

#[test]
fn table_eval() {
    let c = Coefficient::Table(Table {
        map: "m".into(),
        points: vec![[0.0, 1.0], [1.0, 3.0]],
    });
    assert_eq!(c.eval(-1.0), 1.0);
    assert_eq!(c.eval(0.5), 2.0);
    assert_eq!(c.eval(2.0), 3.0);
    assert_eq!(c.maps(), Some("m"));
    assert_eq!(Coefficient::Constant(4.0).eval(9.0), 4.0);
    assert_eq!(Coefficient::Constant(4.0).maps(), None);
}

#[test]
fn table_not_increasing() {
    let e = study_err("study-table-not-increasing.json");
    assert!(
        e.contains("diffusion") && e.contains("strictly increasing"),
        "{e}"
    );
}

#[test]
fn table_negative_diffusion() {
    let e = study_err("study-table-negative-diffusion.json");
    assert!(e.contains("diffusion") && e.contains("> 0"), "{e}");
}

#[test]
fn perfusion_without_boundary() {
    let e = study_err("study-perfusion-no-boundary.json");
    assert!(e.contains("perfusion.boundaries"), "{e}");
}

#[test]
fn perfusion_duplicate_tag() {
    let e = study_err("study-perfusion-duplicate-tag.json");
    assert!(e.contains("duplicate") && e.contains("portal_wall"), "{e}");
}

#[test]
fn unknown_map_lists_available() {
    let scene = Scene::load(data("scene-maps.json")).unwrap();
    let mut study = Study::load(data("study-perfusion.json")).unwrap();
    check_maps(&study, &scene).unwrap();
    study
        .perfusion
        .as_mut()
        .unwrap()
        .direction
        .as_mut()
        .unwrap()
        .map = "zonation2".into();
    let e = check_maps(&study, &scene).unwrap_err().to_string();
    assert!(e.contains("zonation2") && e.contains("zonation"), "{e}");
}

#[test]
fn milestone_1_studies_still_load() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata");
    // The studies of milestone 1: later studies (lobule_toy) use maps and perfusion.
    let files = [
        root.join("contracts/study-minimal.json"),
        root.join("studies/tissue_oxygen/study.json"),
    ];
    for f in files {
        let s = Study::load(&f).unwrap_or_else(|e| panic!("{}: {e}", f.display()));
        assert!(s.perfusion.is_none());
        for field in &s.fields {
            assert!(matches!(field.diffusion, Coefficient::Constant(_)));
            assert_eq!(field.porosity, Coefficient::Constant(1.0));
            assert!(!field.advection);
        }
    }
}

/// The JSON of the file `name` of `testdata/contracts`.
fn json(name: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data(name)).unwrap()).unwrap()
}

/// The error of `Study::from_value` for `study-perfusion.json` changed by `change`.
fn perfusion_study_err(change: impl FnOnce(&mut serde_json::Value)) -> String {
    let mut value = json("study-perfusion.json");
    change(&mut value);
    Study::from_value(value, &data("study-perfusion.json"))
        .unwrap_err()
        .to_string()
}

#[test]
fn table_needs_two_points() {
    let e = perfusion_study_err(|v| {
        v["fields"][0]["diffusion"]["points"] = serde_json::json!([[0.0, 500.0]]);
    });
    assert_eq!(
        e,
        "field 'tracer': diffusion: table needs at least 2 points"
    );
}

#[test]
fn decay_table_is_nonnegative() {
    // A table output of 0 is a valid decay, a negative one is not.
    let mut value = json("study-perfusion.json");
    value["fields"][0]["decay"] =
        serde_json::json!({"map": "zonation", "points": [[0.0, 0.0], [1.0, 0.5]]});
    Study::from_value(value, &data("study-perfusion.json")).unwrap();
    let e = perfusion_study_err(|v| {
        v["fields"][0]["decay"] =
            serde_json::json!({"map": "zonation", "points": [[0.0, 0.1], [1.0, -0.5]]});
    });
    assert_eq!(e, "field 'tracer': decay must be >= 0, got -0.5");
}

#[test]
fn advection_needs_perfusion() {
    let e = perfusion_study_err(|v| {
        v.as_object_mut().unwrap().remove("perfusion");
    });
    assert_eq!(e, "field 'tracer': advection needs a 'perfusion' section");
    // Without advection the same study is valid.
    let mut value = json("study-perfusion.json");
    value.as_object_mut().unwrap().remove("perfusion");
    value["fields"][0]["advection"] = serde_json::Value::from(false);
    Study::from_value(value, &data("study-perfusion.json")).unwrap();
}

#[test]
fn scene_map_rules() {
    let err = |change: &dyn Fn(&mut serde_json::Value)| {
        let mut value = json("scene-maps.json");
        change(&mut value);
        Scene::from_value(value, &data("scene-maps.json"))
            .unwrap_err()
            .to_string()
    };
    assert_eq!(
        err(&|v| v["maps"][0]["id"] = "2zonation".into()),
        "map id '2zonation' must match ^[A-Za-z][A-Za-z0-9_]*$"
    );
    assert_eq!(
        err(&|v| v["maps"][0]["id"] = "zonation-1".into()),
        "map id 'zonation-1' must match ^[A-Za-z][A-Za-z0-9_]*$"
    );
    assert_eq!(
        err(&|v| {
            let map = v["maps"][0].clone();
            v["maps"].as_array_mut().unwrap().push(map);
        }),
        "duplicate map id 'zonation'"
    );
    for px in [0.0, -1.5] {
        assert_eq!(
            err(&|v| v["maps"][0]["um_per_px"] = px.into()),
            format!("map 'zonation': um_per_px must be > 0, got {px}")
        );
    }
    // Without no_value the map is valid: NaN pixels are the only ones without data.
    let mut value = json("scene-maps.json");
    value["maps"][0].as_object_mut().unwrap().remove("no_value");
    let scene = Scene::from_value(value, &data("scene-maps.json")).unwrap();
    assert_eq!(scene.maps[0].no_value, None);
}

fn cells_study(cells: serde_json::Value) -> Study {
    let mut v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(data("study-perfusion.json")).unwrap())
            .unwrap();
    v["cells"] = cells;
    Study::from_value(v, &data("study-perfusion.json")).unwrap()
}

fn cells_json() -> serde_json::Value {
    serde_json::json!({
        "model": "cell.xml",
        "solver": "engine",
        "time_unit_s": 60.0,
        "areas": ["a", "b"],
        "species": [{"species": "S", "field": "tracer"}],
        "volumes": {"blood": "Vb", "cells": "Vc"},
        "parameters": [
            {"id": "pattern", "value": 7.0,
             "replace": {"map": "zonation", "above": 0.5, "value": 6.0}},
            {"id": "position", "value": {"map": "zonation", "points": [[0.0, 0.0], [1.0, 1.0]]}}
        ],
        "split_step": 1.0,
        "rtol": 1e-5,
        "atol": 1e-8,
        "outputs": ["flux"],
        "balance": false
    })
}

#[test]
fn cells_round_trip() {
    let cells = cells_json();
    let study = cells_study(cells.clone());
    let spec = study.cells.as_ref().unwrap();
    assert_eq!(spec.solver, contracts::CellSolverKind::Engine);
    assert_eq!(serde_json::to_value(spec).unwrap(), cells);
}

#[test]
fn cells_defaults() {
    let study = cells_study(serde_json::json!({
        "model": "cell.xml",
        "time_unit_s": 1.0,
        "species": [],
        "volumes": {"blood": "Vb", "cells": "Vc"},
        "parameters": [],
        "split_step": 0.5
    }));
    let spec = study.cells.unwrap();
    assert_eq!(spec.solver, contracts::CellSolverKind::Batched);
    assert_eq!(spec.areas, None);
    assert_eq!((spec.rtol, spec.atol), (1e-6, 1e-9));
    assert!(spec.outputs.is_empty());
    assert!(spec.balance);
}

#[test]
fn cells_tolerances_of_0_or_below_are_refused_by_name() {
    for key in ["rtol", "atol"] {
        for value in [0.0, -1e-6] {
            let mut v: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(data("study-perfusion.json")).unwrap(),
            )
            .unwrap();
            let mut cells = cells_json();
            cells[key] = value.into();
            v["cells"] = cells;
            let error = Study::from_value(v, &data("study-perfusion.json"))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(&format!("cells.{key} must be > 0, got {value}")),
                "{key} {value}: {error}"
            );
        }
    }
}

#[test]
fn cells_unknown_field_lists_fields() {
    let scene = Scene::load(data("scene-maps.json")).unwrap();
    let mut c = cells_json();
    c["species"][0]["field"] = "nope".into();
    let e = contracts::check_cells(&cells_study(c), &scene)
        .unwrap_err()
        .to_string();
    assert!(e.contains("nope") && e.contains("tracer"), "{e}");
}

#[test]
fn cells_unknown_map_lists_maps() {
    let scene = Scene::load(data("scene-maps.json")).unwrap();
    let mut c = cells_json();
    c["parameters"][0]["replace"]["map"] = "necrosis".into();
    let e = contracts::check_cells(&cells_study(c), &scene)
        .unwrap_err()
        .to_string();
    assert!(e.contains("necrosis") && e.contains("zonation"), "{e}");
    let mut c = cells_json();
    c["parameters"][1]["value"]["map"] = "gone".into();
    let e = contracts::check_cells(&cells_study(c), &scene)
        .unwrap_err()
        .to_string();
    assert!(e.contains("gone") && e.contains("zonation"), "{e}");
}

#[test]
fn cells_split_step_positive() {
    let scene = Scene::load(data("scene-maps.json")).unwrap();
    contracts::check_cells(&cells_study(cells_json()), &scene).unwrap();
    for bad in [0.0, -1.0] {
        let mut c = cells_json();
        c["split_step"] = bad.into();
        let e = contracts::check_cells(&cells_study(c), &scene)
            .unwrap_err()
            .to_string();
        assert!(e.contains("split_step"), "{e}");
    }
    // time.dt must not exceed split_step
    let study = cells_study(cells_json());
    let dt = study.time.dt;
    let mut c = cells_json();
    c["split_step"] = (dt / 2.0).into();
    let e = contracts::check_cells(&cells_study(c), &scene)
        .unwrap_err()
        .to_string();
    assert!(e.contains("time.dt") && e.contains("split_step"), "{e}");
}

#[test]
fn lobules_scene_loads_with_defaults() {
    let dir = std::env::temp_dir().join(format!("voxstrata-lobules-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("scene.json");
    std::fs::write(
        &file,
        r#"{"version": "scene/1", "dimension": 2, "units": {"length": "um"},
            "mesh": {"format": "lobules",
                     "centre": {"tag": "c"}, "corner": {"tag": "p"},
                     "outer_tag": "o", "area_tag": "a",
                     "zonation": {"map": "zonation"}}}"#,
    )
    .unwrap();
    let scene = Scene::load(&file).unwrap();
    let MeshSource::Lobules(spec) = &scene.mesh else {
        panic!("not lobules: {:?}", scene.mesh)
    };
    assert_eq!(spec.lobule_radius_um, 300.0);
    assert_eq!(spec.rings, 0);
    assert_eq!(spec.jitter, 0.0);
    assert_eq!(spec.seed, 0);
    assert_eq!(spec.centre.radius_um, 30.0);
    assert_eq!(spec.corner.radius_um, 25.0);
    assert_eq!(spec.size.wall_um, 5.0);
    assert_eq!(spec.size.interior_um, 20.0);
    assert_eq!(scene.map_ids(), ["zonation"]);
    assert!(scene.mesh.path().is_none());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn zonation_um_per_px_is_refused() {
    // The zonation is a field on the mesh, without a raster: scene-lobules.json has no
    // um_per_px, and a zonation with one is a parse error naming it.
    let mut value = json("scene-lobules.json");
    assert_eq!(
        value["mesh"]["zonation"],
        serde_json::json!({"map": "zonation"})
    );
    Scene::from_value(value.clone(), &data("scene-lobules.json")).unwrap();
    value["mesh"]["zonation"] = serde_json::json!({"map": "z", "um_per_px": 2});
    let e = Scene::from_value(value, &data("scene-lobules.json")).unwrap_err();
    assert!(matches!(e, contracts::ContractError::Parse { .. }), "{e:?}");
    assert!(e.to_string().contains("um_per_px"), "{e}");
}

#[test]
fn lobules_scene_full_round_trip() {
    let scene = Scene::load(data("scene-lobules.json")).unwrap();
    let text = std::fs::read_to_string(data("scene-lobules.json")).unwrap();
    let original: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(serde_json::to_value(&scene).unwrap(), original);
}

#[test]
fn lobule_size_field() {
    let scene = Scene::load(data("scene-lobules.json")).unwrap();
    let MeshSource::Lobules(spec) = &scene.mesh else {
        panic!()
    };
    let f = spec.size_field();
    assert_eq!(
        (f.min_um, f.max_um, f.dist_min_um, f.dist_max_um),
        (5.0, 20.0, 10.0, 200.0)
    );
    assert_eq!(f.walls, ["central_wall", "portal_wall"]);
}

#[test]
fn polygons_scene_resolves_its_path() {
    let scene = Scene::load(data("scene-polygons.json")).unwrap();
    let MeshSource::Polygons { path, size } = &scene.mesh else {
        panic!()
    };
    assert!(path.is_absolute());
    assert!(path.ends_with("testdata/contracts/polygons-minimal.geojson"));
    assert!(path.is_file());
    assert_eq!(size.walls, ["central_wall"]);
    assert!(scene.map_ids().is_empty());
}

#[test]
fn a_vessels_scene_round_trips() {
    let scene = Scene::load(data("scene-vessels.json")).unwrap();
    let MeshSource::Vessels(spec) = &scene.mesh else {
        panic!("{:?}", scene.mesh)
    };
    assert_eq!(
        spec.bounds_um,
        [[-5000.0, -5000.0, 0.0], [110000.0, 110000.0, 25000.0]]
    );
    assert_eq!(spec.radius_cutoff_um, 0.0);
    assert_eq!(spec.size.wall_um, 300.0);
    assert_eq!(spec.size.interior_um, 5000.0);
    assert!(!spec.clip);
    // `clip` is left out of the JSON again when it is false, as `no_value` is on a map.
    let text = serde_json::to_string(&scene.mesh).unwrap();
    assert!(!text.contains("clip"), "{text}");
}

#[test]
fn a_vessel_size_round_trips_its_bead() {
    let with: VesselSize =
        serde_json::from_str(r#"{"wall_um": 30, "interior_um": 200, "bead_um": 50}"#).unwrap();
    assert_eq!(with.bead_um, Some(50.0));

    // Absent, it stays absent: the default belongs to `vessels::bead_radius`, not to the file.
    let scene = Scene::load(data("scene-vessels.json")).unwrap();
    let MeshSource::Vessels(spec) = &scene.mesh else {
        panic!("{:?}", scene.mesh)
    };
    assert_eq!(spec.size.bead_um, None);
    let text = serde_json::to_string(&scene.mesh).unwrap();
    assert!(!text.contains("bead_um"), "{text}");
}

#[test]
fn a_vessels_path_resolves_against_the_scene() {
    let scene = Scene::load(data("scene-vessels.json")).unwrap();
    let MeshSource::Vessels(spec) = &scene.mesh else {
        panic!()
    };
    assert!(spec.path.is_absolute());
    assert!(spec.path.ends_with("testdata/contracts/vessels-set"));
    assert!(spec.path.is_dir());
    assert_eq!(scene.mesh.path(), Some(spec.path.as_path()));
}

#[test]
fn a_vessels_scene_of_dimension_2_is_refused() {
    let error = Scene::load(data("scene-bad-vessels-2d.json")).unwrap_err();
    let message = format!("{error}");
    assert!(message.contains("vessels"), "{message}");
    assert!(message.contains('2'), "{message}");
}

#[test]
fn vessel_bounds_um_must_be_a_box() {
    let error = Scene::load(data("scene-bad-vessels-bounds.json")).unwrap_err();
    let message = format!("{error}");
    assert!(message.contains("bounds_um"), "{message}");
    assert!(message.contains('y'), "{message}");
}

#[test]
fn gmsh_scenes_still_load() {
    let mut n = 0;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata");
    let mut stack = vec![root];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(dir).unwrap() {
            let p = entry.unwrap().path();
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            if p.is_dir() {
                stack.push(p);
            } else if name.starts_with("scene") && name.ends_with(".json") && !name.contains("bad")
            {
                let Ok(scene) = Scene::load(&p) else {
                    panic!("{} does not load", p.display())
                };
                if let MeshSource::Gmsh { path } = &scene.mesh {
                    assert!(path.is_absolute());
                    n += 1;
                }
            }
        }
    }
    assert!(n >= 3, "only {n} gmsh scenes found");
}

#[test]
fn lobule_parameters_out_of_range() {
    for (file, key) in [
        ("scene-lobules-bad-radius.json", "lobule_radius_um"),
        ("scene-lobules-bad-jitter.json", "jitter"),
        ("scene-lobules-bad-rings.json", "rings"),
        ("scene-lobules-bad-veins-touch.json", "centre.radius_um"),
        ("scene-lobules-bad-corner.json", "corner.radius_um"),
        ("scene-lobules-bad-size.json", "size.wall_um"),
        ("scene-lobules-bad-map-clash.json", "zonation.map"),
        ("scene-lobules-bad-tags.json", "area_tag"),
    ] {
        let e = Scene::load(data(file)).unwrap_err();
        assert!(matches!(e, contracts::ContractError::Invalid(_)), "{file}");
        assert!(e.to_string().contains(key), "{file}: {e}");
    }
}

#[test]
fn size_field_rules() {
    let base = serde_json::from_str::<serde_json::Value>(
        &std::fs::read_to_string(data("scene-polygons.json")).unwrap(),
    )
    .unwrap();
    let load = |key: &str, v: f64| {
        let mut d = base.clone();
        d["mesh"]["size"][key] = serde_json::json!(v);
        Scene::from_value(d, &data("scene-polygons.json"))
    };
    for (key, v) in [
        ("min_um", 30.0),
        ("min_um", -1.0),
        ("max_um", 1.0),
        ("dist_min_um", 200.0),
        ("dist_min_um", -1.0),
        ("dist_max_um", 10.0),
    ] {
        let e = load(key, v).unwrap_err().to_string();
        assert!(e.contains("size."), "{key}={v}: {e}");
        assert!(e.contains(key), "{key}={v}: {e}");
    }
    assert!(load("dist_min_um", 0.0).is_ok());
}

fn polygons_err(name: &str) -> String {
    Polygons::load(data(name)).unwrap_err().to_string()
}

#[test]
fn polygons_load() {
    let p = Polygons::load(data("polygons-minimal.geojson")).unwrap();
    assert_eq!(p.areas.len(), 2);
    assert_eq!(p.edges.len(), 3);
    assert_eq!((p.areas[0].tag.as_str(), p.areas[0].value), ("tissue", 1));
    assert_eq!(p.areas[0].rings.len(), 1);
    assert_eq!((p.areas[1].tag.as_str(), p.areas[1].value), ("necrotic", 2));
    assert_eq!(p.areas[1].rings.len(), 2);
    assert_eq!(p.edges[0].tag, "central_wall");
    assert_eq!(p.edges[0].points[1], [20.0, 10.0]);
    assert!(p.edges.iter().all(|e| e.value == 1));
}

#[test]
fn polygons_refuse_bad_kinds() {
    assert!(polygons_err("polygons-bad-kind.geojson").contains("volume"));
    let e = polygons_err("polygons-bad-linestring-area.geojson");
    assert!(e.contains("tissue") && e.contains("LineString"), "{e}");
    let e = polygons_err("polygons-bad-tag-both.geojson");
    assert!(
        e.contains("tissue") && e.contains("area and as an edge"),
        "{e}"
    );
    let e = polygons_err("polygons-bad-value.geojson");
    assert!(e.contains("value"), "{e}");
}

/// A vein radius may be left out (its default) but not `null`: `Scene::load` refuses it as the
/// schema does.
#[test]
fn null_hole_radius_is_refused() {
    let text = std::fs::read_to_string(data("scene-lobules.json")).unwrap();
    let lobules: serde_json::Value = serde_json::from_str(&text).unwrap();
    let schema = jsonschema::validator_for(&contracts::schema_scene()).unwrap();
    for hole in ["centre", "corner"] {
        let mut doc = lobules.clone();
        doc["mesh"][hole]["radius_um"] = serde_json::Value::Null;
        assert!(!schema.is_valid(&doc), "{hole}");
        let e = Scene::from_value(doc.clone(), &data("scene.json")).unwrap_err();
        assert!(
            e.to_string()
                .contains("radius_um must be a number, got null"),
            "{hole}: {e}"
        );
        doc["mesh"][hole]
            .as_object_mut()
            .unwrap()
            .remove("radius_um");
        assert!(schema.is_valid(&doc), "{hole}");
        assert!(
            Scene::from_value(doc, &data("scene.json")).is_ok(),
            "{hole}"
        );
    }
}

#[test]
fn schema_carries_the_hole_radius_defaults() {
    let schema = contracts::schema_scene();
    let variants = schema["$defs"]["MeshSource"]["oneOf"].as_array().unwrap();
    let lobules = variants
        .iter()
        .find(|v| v["properties"].get("centre").is_some())
        .expect("lobules variant")["properties"]
        .clone();
    for (hole, default) in [("centre", 30.0), ("corner", 25.0)] {
        let node = &lobules[hole];
        let radius = &node["properties"]["radius_um"];
        assert_eq!(radius["default"], serde_json::json!(default), "{hole}");
        assert_eq!(radius["exclusiveMinimum"], serde_json::json!(0), "{hole}");
        assert_eq!(node["required"], serde_json::json!(["tag"]), "{hole}");
    }
}

fn result_meta(name: &str) -> Result<ResultMeta, String> {
    ResultMeta::from_value(json(name)).map_err(|e| e.to_string())
}

#[test]
fn result_meta_round_trip() {
    for name in ["result-meta-minimal.json", "result-meta-raster.json"] {
        let meta = result_meta(name).unwrap();
        let original: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(data(name)).unwrap()).unwrap();
        assert_eq!(serde_json::to_value(&meta).unwrap(), original, "{name}");
    }
    let raster = result_meta("result-meta-raster.json")
        .unwrap()
        .raster
        .unwrap();
    assert_eq!(raster.levels, 3);
    assert_eq!(raster.shapes[1], [130, 150]);
}

/// The attributes of a 3D result: `dimension` 3, the tags of the tetrahedra (`dim` 3) and of
/// their faces (`dim` 2), read and written unchanged.
#[test]
fn result_meta_round_trips_dimension_3() {
    let name = "result-meta-3d.json";
    let meta = result_meta(name).unwrap();
    assert_eq!(meta.version, "result/4");
    assert_eq!(meta.dimension, 3);
    let dims: Vec<(&str, u32)> = meta.tags.iter().map(|t| (t.name.as_str(), t.dim)).collect();
    assert_eq!(
        dims,
        [("central_wall", 2), ("portal_wall", 2), ("tissue", 3)]
    );
    let original: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(data(name)).unwrap()).unwrap();
    assert_eq!(serde_json::to_value(&meta).unwrap(), original);
    // The 2D fixtures read as result/4 of dimension 2.
    for name in ["result-meta-minimal.json", "result-meta-raster.json"] {
        assert_eq!(result_meta(name).unwrap().dimension, 2, "{name}");
    }
}

/// A tag is of the cells (`dim == dimension`) or of their facets (`dim == dimension - 1`); any
/// other dimension is an error naming the tag. A 3D result has no raster.
#[test]
fn tag_dim_out_of_range_is_error() {
    let read = |doc: serde_json::Value| -> String {
        let meta: ResultMeta = serde_json::from_value(doc).unwrap();
        meta.check().unwrap_err().to_string()
    };
    let mut doc = json("result-meta-3d.json");
    doc["tags"][0] = serde_json::json!({"name": "x", "dim": 1});
    assert_eq!(
        read(doc),
        "tag 'x': dim must be 2 or 3 in a 3D result, got 1"
    );
    let mut doc = json("result-meta-minimal.json");
    doc["tags"][0] = serde_json::json!({"name": "x", "dim": 3});
    assert_eq!(
        read(doc),
        "tag 'x': dim must be 1 or 2 in a 2D result, got 3"
    );
    let mut doc = json("result-meta-3d.json");
    doc["raster"] = json("result-meta-raster.json")["raster"].clone();
    assert_eq!(
        read(doc),
        "raster: a 3D result has none (the raster is 2D only)"
    );
}

/// The root attributes name the optional groups the store has: absent means false, `true` is
/// written and read back, a group which is not there is not written at all, and a value which
/// is not a boolean is refused.
#[test]
fn optional_groups_are_named() {
    let meta = result_meta("result-meta-minimal.json").unwrap();
    let groups = |m: &ResultMeta| [m.flow, m.vessels, m.properties, m.totals, m.run];
    assert_eq!(groups(&meta), [false; 5]);
    let text = serde_json::to_value(&meta).unwrap();
    for key in ["flow", "vessels", "properties", "totals", "run"] {
        assert!(text.get(key).is_none(), "{key}");
    }
    let mut doc = json("result-meta-minimal.json");
    doc["flow"] = serde_json::json!(true);
    doc["totals"] = serde_json::json!(true);
    let meta: ResultMeta = serde_json::from_value(doc.clone()).unwrap();
    meta.check().unwrap();
    assert_eq!(groups(&meta), [true, false, false, true, false]);
    assert_eq!(serde_json::to_value(&meta).unwrap()["flow"], true);
    doc["vessels"] = serde_json::json!("yes");
    assert!(ResultMeta::from_value(doc).is_err());
}

/// A store of `result/1` (before 3D results, so without `dimension`) is refused with what to
/// do, not with the field it lacks.
#[test]
fn result_1_is_refused() {
    let e = result_meta("result-meta-bad-version.json").unwrap_err();
    assert_eq!(e, "result/1 is no longer read: rerun with this voxstrata");
    let mut doc = json("result-meta-minimal.json");
    doc["version"] = serde_json::json!("result/5");
    let meta: ResultMeta = serde_json::from_value(doc).unwrap();
    assert_eq!(
        meta.check().unwrap_err().to_string(),
        "unsupported contract version 'result/5', expected 'result/4'"
    );
}

#[test]
fn result_meta_rejects() {
    for (name, word) in [
        ("unknown-field", "extra"),
        (
            "version",
            "result/1 is no longer read: rerun with this voxstrata",
        ),
        ("dimension", "dimension must be 2 or 3, got 4"),
        ("written", "written"),
        ("complete", "complete"),
        ("times", "times"),
        ("duplicate-field", "glucose"),
        ("levels", "levels"),
        ("shapes", "shapes"),
        ("um-per-px", "um_per_px"),
        (
            "tag-dim",
            "tag 'tissue': dim must be 1 or 2 in a 2D result, got 0",
        ),
        ("duplicate-tag", "tissue"),
        ("duplicate-cell-value", "protein"),
        ("shape-zero", "shapes"),
    ] {
        let e = result_meta(&format!("result-meta-bad-{name}.json")).unwrap_err();
        assert!(e.contains(word), "{name}: {e}");
    }
}

#[test]
fn result_schema_rejects_what_it_can_express() {
    // Rules JSON Schema cannot state (uniqueness by key, cross-field rules) are only in `check`.
    for name in [
        "unknown-field",
        "version",
        "dimension",
        "levels",
        "um-per-px",
        "tag-dim",
    ] {
        let file = format!("result-meta-bad-{name}.json");
        assert!(!schema_accepts(contracts::schema_result(), &file), "{name}");
    }
    for file in [
        "result-meta-minimal.json",
        "result-meta-raster.json",
        "result-meta-3d.json",
    ] {
        assert!(schema_accepts(contracts::schema_result(), file), "{file}");
    }
}

#[test]
fn reserved_tag_names_are_refused() {
    for name in ["depth", "_boundary_", "_regions_", "pde_floating"] {
        assert!(contracts::RESERVED_TAGS.contains(&name), "{name}");
    }
    let read = |name: &str| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(data(name)).unwrap()).unwrap()
    };
    for reserved in contracts::RESERVED_TAGS {
        let mut p = read("polygons-minimal.geojson");
        p["features"][0]["properties"]["tag"] = serde_json::json!(reserved);
        let e = Polygons::from_value(p, &data("polygons-minimal.geojson"))
            .unwrap_err()
            .to_string();
        assert!(e.contains(reserved) && e.contains("reserved"), "{e}");
        let mut s = read("scene-lobules.json");
        s["mesh"]["area_tag"] = serde_json::json!(reserved);
        let e = Scene::from_value(s, &data("scene-lobules.json"))
            .unwrap_err()
            .to_string();
        assert!(e.contains("area_tag") && e.contains("reserved"), "{e}");
    }
}

/// `solver.linear_rtol`: 1e-10 by default, a number in (0, 1) otherwise; 0 and 1 are refused,
/// naming the key. The default is not written back.
#[test]
fn linear_rtol_default_and_bounds() {
    let study = Study::load(data("study-minimal.json")).unwrap();
    assert_eq!(study.solver.linear_rtol, 1e-10);
    assert_eq!(contracts::SolverOptions::default().linear_rtol, 1e-10);
    assert!(
        serde_json::to_value(&study.solver).unwrap()["linear_rtol"].is_null(),
        "{:?}",
        study.solver
    );

    let mut value = json("study-minimal.json");
    value["solver"]["linear_rtol"] = serde_json::json!(1e-6);
    let study = Study::from_value(value, &data("study-minimal.json")).unwrap();
    assert_eq!(study.solver.linear_rtol, 1e-6);
    assert_eq!(study.solver.petsc_options, "-ksp_type cg");
    assert_eq!(
        serde_json::to_value(&study.solver).unwrap()["linear_rtol"],
        serde_json::json!(1e-6)
    );

    for rtol in [0.0, 1.0, -1e-6, 2.0] {
        let mut value = json("study-minimal.json");
        value["solver"]["linear_rtol"] = serde_json::json!(rtol);
        let e = Study::from_value(value, &data("study-minimal.json"))
            .unwrap_err()
            .to_string();
        assert!(e.contains("solver.linear_rtol"), "{rtol}: {e}");
        assert!(e.contains("(0, 1)"), "{rtol}: {e}");
    }
}

#[test]
fn slide_field_round_trips() {
    let with: serde_json::Value = serde_json::json!({
        "version": "scene/1",
        "dimension": 2,
        "units": {"length": "um"},
        "mesh": {"format": "gmsh", "path": "mesh.msh"},
        "slide": {"name": "mouse_apap_281mg_m1_he", "um_per_px": 0.2210677572676025}
    });
    let scene = Scene::from_value(with.clone(), &data("scene-slide.json")).unwrap();
    let slide = scene.slide.clone().unwrap();
    assert_eq!(slide.name, "mouse_apap_281mg_m1_he");
    assert_eq!(slide.um_per_px, 0.2210677572676025);
    assert_eq!(
        serde_json::to_value(&scene).unwrap()["slide"],
        with["slide"]
    );
    assert!(schema_accepts(
        contracts::schema_scene(),
        "scene-slide.json"
    ));
    // Without it the scene is as before and writes no key.
    let scene = Scene::load(data("scene-minimal.json")).unwrap();
    assert!(scene.slide.is_none());
    assert!(serde_json::to_value(&scene).unwrap().get("slide").is_none());
}

#[test]
fn invalid_slide_is_refused() {
    let err = |slide: serde_json::Value| {
        let mut value = json("scene-slide.json");
        value["slide"] = slide;
        Scene::from_value(value, &data("scene-slide.json"))
            .unwrap_err()
            .to_string()
    };
    for px in [0.0, -0.2] {
        assert_eq!(
            err(serde_json::json!({"name": "s", "um_per_px": px})),
            format!("slide: um_per_px must be > 0 and finite, got {px}")
        );
    }
    // JSON has no NaN: it arrives as null, which is no number.
    assert!(err(serde_json::json!({"name": "s", "um_per_px": f64::NAN})).contains("null"));
    assert_eq!(
        err(serde_json::json!({"name": "", "um_per_px": 0.2})),
        "slide: name must not be empty"
    );
    let nan = contracts::Slide {
        name: "s".into(),
        um_per_px: f64::NAN,
    };
    assert!(nan.check().unwrap_err().to_string().contains("NaN"));
    // The result carries the same rule.
    let mut meta = json("result-meta-minimal.json");
    meta["slide"] = serde_json::json!({"name": "s", "um_per_px": 0.0});
    let meta: ResultMeta = serde_json::from_value(meta).unwrap();
    assert!(
        meta.check()
            .unwrap_err()
            .to_string()
            .contains("um_per_px must be > 0")
    );
}

#[test]
fn lobules_3d_default_axial() {
    let scene = Scene::load(data("scene-lobules-3d.json")).unwrap();
    assert_eq!(scene.dimension, 3);
    let MeshSource::Lobules(spec) = &scene.mesh else {
        panic!("not lobules: {:?}", scene.mesh)
    };
    assert_eq!(spec.axial, None);
    assert_eq!(
        spec.axial(),
        AxialSpec {
            height_um: 600.0,
            spacing_um: 300.0
        }
    );
    let scene = Scene::load(data("scene-lobules-3d-axial.json")).unwrap();
    let MeshSource::Lobules(spec) = &scene.mesh else {
        panic!("not lobules: {:?}", scene.mesh)
    };
    assert_eq!(
        spec.axial(),
        AxialSpec {
            height_um: 150.0,
            spacing_um: 75.0
        }
    );
    // Written back as read: no axial when there was none.
    for f in ["scene-lobules-3d.json", "scene-lobules-3d-axial.json"] {
        let text = std::fs::read_to_string(data(f)).unwrap();
        let original: serde_json::Value = serde_json::from_str(&text).unwrap();
        let scene = Scene::load(data(f)).unwrap();
        assert_eq!(serde_json::to_value(&scene).unwrap(), original, "{f}");
        assert!(schema_accepts(contracts::schema_scene(), f), "{f}");
    }
    // A key of the axial extent alone takes the default of the other.
    let mut value = json("scene-lobules-3d.json");
    value["mesh"]["axial"] = serde_json::json!({"spacing_um": 100});
    let scene = Scene::from_value(value, &data("scene-lobules-3d.json")).unwrap();
    let MeshSource::Lobules(spec) = &scene.mesh else {
        panic!("not lobules")
    };
    assert_eq!(spec.axial().height_um, 600.0);
    assert_eq!(spec.axial().spacing_um, 100.0);
}

#[test]
fn dimension_rules_of_the_sources() {
    for (file, message) in [
        (
            "scene-bad-axial-2d.json",
            "mesh.axial is for scenes of dimension 3, this scene has dimension 2",
        ),
        (
            "scene-bad-axial-height.json",
            "mesh.axial.height_um must be > 0, got 0",
        ),
        (
            "scene-bad-axial-spacing.json",
            "mesh.axial.spacing_um must be > 0, got 0",
        ),
        (
            "scene-bad-polygons-3d.json",
            "mesh.format polygons is 2D: a scene of dimension 3 takes a gmsh or a lobules mesh",
        ),
        (
            "scene-bad-maps-3d.json",
            "maps are 2D rasters: a scene of dimension 3 takes none (the zonation of a lobules \
             mesh is generated)",
        ),
    ] {
        match Scene::load(data(file)) {
            Err(ContractError::Invalid(m)) => assert_eq!(m, message, "{file}"),
            other => panic!("{file}: {other:?}"),
        }
    }
    let mut value = json("scene-minimal.json");
    value["dimension"] = serde_json::json!(3);
    Scene::from_value(value, &data("scene-minimal.json")).unwrap();
    let mut value = json("scene-lobules-3d-axial.json");
    value["mesh"]["axial"]["spacing_um"] = serde_json::json!(-1.0);
    let e = Scene::from_value(value, &data("scene-lobules-3d-axial.json")).unwrap_err();
    assert_eq!(e.to_string(), "mesh.axial.spacing_um must be > 0, got -1");
    for f in [
        "scene-bad-axial-height.json",
        "scene-bad-axial-spacing.json",
    ] {
        assert!(!schema_accepts(contracts::schema_scene(), f), "{f}");
    }
}

#[test]
fn the_vessels_study_validates() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/vessels");
    let scene = Scene::load(dir.join("vessels_10.scene.json")).unwrap();
    assert_eq!(scene.dimension, 3);
    let MeshSource::Vessels(spec) = &scene.mesh else {
        panic!("the vessels scene is a vessels mesh source");
    };
    assert!(
        spec.path.join("graphs/A.arrow").is_file(),
        "{:?}",
        spec.path
    );

    let study = Study::load(dir.join("vessels_10.study.json")).unwrap();
    // The study imposes its conditions on the terminal faces of the mesh, and only a scene that
    // carves its terminals as beads has any: the pair has to be the beads scene. The points
    // scene of the same set is meshed without a terminal face at all, and a study of it waits on
    // the well model, which imposes the condition at the point instead.
    let paired = Scene::load(&study.scene).unwrap();
    let MeshSource::Vessels(paired) = &paired.mesh else {
        panic!("the study of the vessels scene is a vessels mesh source");
    };
    assert_eq!(paired.terminals, contracts::TerminalKind::Beads);
    assert!(paired.size.bead_um.is_some());

    let perfusion = study.perfusion.as_ref().unwrap();
    // A 3D scene takes no maps, so there is no gradient to orient the permeability along: the
    // perfusion names no direction and K is isotropic.
    assert!(perfusion.direction.is_none());
    let pressures: Vec<(&str, f64)> = perfusion
        .boundaries
        .iter()
        .map(|b| (b.tag.as_str(), b.pressure))
        .collect();
    // Each pressure is the mean of what the graphs state at the terminals of that tree: 26.02,
    // 8.36 and 4.05 mmHg.
    assert_eq!(
        pressures,
        [
            ("A_terminal", 3468.4),
            ("P_terminal", 1113.9),
            ("V_terminal", 540.4)
        ]
    );

    // The substance arrives at the two inflow trees and leaves with the flow at V, which is left
    // out and so is free outflow.
    let inlets: Vec<(&str, Condition)> = study.fields[0]
        .boundaries
        .iter()
        .map(|b| (b.tag.as_str(), b.condition))
        .collect();
    assert_eq!(
        inlets,
        [
            ("A_terminal", Condition::Dirichlet { value: 1.0 }),
            ("P_terminal", Condition::Dirichlet { value: 1.0 })
        ]
    );

    check_maps(&study, &scene).unwrap();
    let back: Study = serde_json::from_value(serde_json::to_value(&study).unwrap()).unwrap();
    assert_eq!(back, study);
}

#[test]
fn the_gadoxetate_study_of_the_vessels_validates() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/vessels");
    let study = Study::load(dir.join("vessels_10_ged.study.json")).unwrap();

    // The study imposes its conditions on the terminal faces, which only a scene that carves its
    // terminals as beads has.
    let scene = Scene::load(&study.scene).unwrap();
    let MeshSource::Vessels(spec) = &scene.mesh else {
        panic!("the gadoxetate study runs on a vessels mesh source");
    };
    assert_eq!(spec.terminals, contracts::TerminalKind::Beads);

    let cells = study
        .cells
        .as_ref()
        .expect("the study couples a cell model");
    assert!(
        cells.model.ends_with("gdeobdtpa_liver.xml"),
        "{:?}",
        cells.model
    );
    // The model states its time in minutes, and the species it takes up from the plasma is the
    // field the flow carries.
    assert_eq!(cells.time_unit_s, 60.0);
    let linked: Vec<(&str, &str)> = cells
        .species
        .iter()
        .map(|s| (s.species.as_str(), s.field.as_str()))
        .collect();
    assert_eq!(linked, [("ged_ext", "ged")]);
    assert_eq!(
        (cells.volumes.blood.as_str(), cells.volumes.cells.as_str()),
        ("Vext", "Vli")
    );
    assert_eq!(cells.outputs, ["SI"]);

    // The blood space starts at the concentration the inflow holds it at, so the run is an
    // infusion and not a bolus: a front entering a block fed through beads of a millimetre has
    // a Courant number in the hundreds at the steps this study takes, and resolving such a
    // front costs more than the picture is worth here.
    let field = (study.fields.iter())
        .find(|f| f.id == "ged")
        .expect("a field ged");
    let inflow: Vec<f64> = (field.boundaries.iter())
        .filter_map(|b| match b.condition {
            contracts::Condition::Dirichlet { value } => Some(value),
            contracts::Condition::Flux { .. } => None,
        })
        .collect();
    assert!(!inflow.is_empty(), "the inflow holds a concentration");
    for value in &inflow {
        assert_eq!(*value, field.initial, "the field starts at its inflow");
    }

    // Both inflow trees feed the tissue, so both carry the substance: their pressures are above
    // the draining one, which the study leaves free.
    let pressures: Vec<(&str, f64)> = study
        .perfusion
        .as_ref()
        .unwrap()
        .boundaries
        .iter()
        .map(|b| (b.tag.as_str(), b.pressure))
        .collect();
    let draining = pressures
        .iter()
        .find(|(tag, _)| *tag == "V_terminal")
        .expect("a draining tree")
        .1;
    for (tag, pressure) in &pressures {
        if *tag != "V_terminal" {
            assert!(
                *pressure > draining,
                "{tag} at {pressure} against {draining}"
            );
        }
    }

    check_maps(&study, &scene).unwrap();
    let back: Study = serde_json::from_value(serde_json::to_value(&study).unwrap()).unwrap();
    assert_eq!(back, study);
}

#[test]
fn k_along_and_the_direction_travel_together() {
    // `k_along` is the permeability along the gradient of the direction map. Without a direction
    // nothing reads it, and a value nothing reads is a trap for whoever tunes it next.
    let text = std::fs::read_to_string(data("study-perfusion.json")).unwrap();
    let mut value: serde_json::Value = serde_json::from_str(&text).unwrap();
    let perfusion = |v: &mut serde_json::Value| v["perfusion"].as_object_mut().unwrap().clone();
    assert!(perfusion(&mut value).contains_key("k_along"));

    value["perfusion"]
        .as_object_mut()
        .unwrap()
        .remove("direction");
    let e = Study::from_value(value.clone(), &data("x.json"))
        .unwrap_err()
        .to_string();
    assert!(e.contains("k_along") && e.contains("direction"), "{e}");

    // Neither of the two is the isotropic perfusion a scene with no maps has to use.
    value["perfusion"]
        .as_object_mut()
        .unwrap()
        .remove("k_along");
    let study = Study::from_value(value.clone(), &data("x.json")).unwrap();
    let p = study.perfusion.as_ref().unwrap();
    assert!(p.k_along.is_none() && p.direction.is_none());

    // A direction with nothing to orient along it is refused the same way.
    let mut back: serde_json::Value = serde_json::from_str(&text).unwrap();
    back["perfusion"].as_object_mut().unwrap().remove("k_along");
    let e = Study::from_value(back, &data("x.json"))
        .unwrap_err()
        .to_string();
    assert!(e.contains("k_along") && e.contains("direction"), "{e}");
}

/// A vessel spec that validates, to vary one field at a time.
fn vessel_spec() -> VesselSpec {
    VesselSpec {
        path: std::path::PathBuf::from("set"),
        bounds_um: [[0.0, 0.0, 0.0], [100000.0, 100000.0, 20000.0]],
        radius_cutoff_um: 1600.0,
        terminals: TerminalKind::Beads,
        size: VesselSize {
            wall_um: 1306.0,
            interior_um: 25000.0,
            bead_um: Some(1633.5),
        },
        clip: false,
    }
}

#[test]
fn point_terminals_refuse_a_bead_size() {
    // A bead size means nothing when no bead is carved, so it is an error, not a silent ignore.
    let mut spec = vessel_spec();
    spec.terminals = TerminalKind::Points;
    let error = spec.validate().unwrap_err().to_string();
    assert!(error.contains("mesh.size.bead_um"), "{error}");
    assert!(error.contains("points"), "{error}");
}

#[test]
fn point_terminals_without_a_bead_size_are_accepted() {
    let mut spec = vessel_spec();
    spec.terminals = TerminalKind::Points;
    spec.size.bead_um = None;
    spec.validate().unwrap();
}

#[test]
fn a_scene_that_does_not_say_still_carves_beads() {
    // The field was added after the first vessel scenes were written, so its absence means what
    // those scenes meant.
    let spec: VesselSpec = serde_json::from_str(
        r#"{"path": "set", "bounds_um": [[0, 0, 0], [1, 1, 1]],
            "size": {"wall_um": 1.0, "interior_um": 2.0}}"#,
    )
    .unwrap();
    assert_eq!(spec.terminals, TerminalKind::Beads);
}

/// The directory of the voxel studies.
fn voxels_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels")
}

/// The voxel study `name` of `testdata/studies/voxels` and its scene, both as loaded.
fn voxel_study(name: &str) -> (Study, Scene) {
    let study = Study::load(voxels_dir().join(name)).unwrap();
    let scene = Scene::load(&study.scene).unwrap();
    (study, scene)
}

/// The scene file of the voxel study `name` as JSON, to vary one field at a time.
fn voxel_json(name: &str) -> serde_json::Value {
    let text = std::fs::read_to_string(voxels_dir().join(name)).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn voxel_spec_of(scene: &Scene) -> &VoxelSpec {
    let MeshSource::Voxels(spec) = &scene.mesh else {
        panic!("not a voxels scene: {:?}", scene.mesh)
    };
    spec
}

#[test]
fn voxel_studies_in_testdata_load() {
    let (beads, beads_scene) = voxel_study("vessels_10_ged_beads.study.json");
    let (trees, trees_scene) = voxel_study("vessels_10_ged_trees.study.json");
    let spec = voxel_spec_of(&beads_scene);
    assert_eq!(spec.terminals, VoxelTerminals::Beads);
    assert_eq!(spec.bounds_um, [[0.0; 3], [100000.0, 100000.0, 20000.0]]);
    assert_eq!(spec.voxel_um, 400.0);
    assert_eq!(spec.bead_um, Some(1200.0));
    assert_eq!(spec.terminal_ball_um, None);
    assert!(!spec.carve_lumen, "beads leave the lumen uncarved");
    assert!(spec.path.is_absolute());
    assert!(
        spec.path.join("graphs/A.arrow").is_file(),
        "{:?}",
        spec.path
    );
    assert_eq!(beads_scene.mesh.path(), Some(spec.path.as_path()));
    check_voxels(&beads, &beads_scene).unwrap();

    // The beads study is the finite element gadoxetate study without its cells, and from an
    // empty tissue: without the cells' uptake the field would stay at its inflow, 0.5 mM, and
    // show no transport.
    let fem = Study::load(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/studies/vessels/vessels_10_ged.study.json"),
    )
    .unwrap();
    let mut fields = fem.fields.clone();
    assert_eq!(fields[0].initial, 0.5);
    fields[0].initial = 0.0;
    assert_eq!(beads.fields, fields);
    assert_eq!(trees.fields[0].initial, 0.0);
    assert_eq!(beads.perfusion, fem.perfusion);
    // Its times but the step: the voxel transport steps with the 0.25 s its accuracy gates chose
    // (the voxel engine's tests check every shipped voxel study against it).
    assert_eq!(
        (beads.time.end, &beads.time.outputs),
        (fem.time.end, &fem.time.outputs)
    );
    assert_eq!(beads.time.dt, 0.25);
    assert!(beads.cells.is_none());

    let spec = voxel_spec_of(&trees_scene);
    assert_eq!(spec.terminals, VoxelTerminals::Trees);
    assert_eq!(spec.terminal_ball_um, Some(4000.0));
    assert_eq!(spec.bead_um, None);
    assert!(
        spec.carve_lumen,
        "trees mode carves the lumen unless told not to"
    );
    check_voxels(&trees, &trees_scene).unwrap();
    let pressures: Vec<(&str, f64)> = (trees.perfusion.as_ref().unwrap().boundaries.iter())
        .map(|b| (b.tag.as_str(), b.pressure))
        .collect();
    assert_eq!(pressures, [("V_root", 540.4)]);

    // The quick example is the beads study over its first 10 s.
    let (quick, quick_scene) = voxel_study("vessels_10_ged_beads_10s.study.json");
    check_voxels(&quick, &quick_scene).unwrap();
    assert_eq!(quick.fields, beads.fields);
    assert_eq!(quick.perfusion, beads.perfusion);
    assert_eq!(quick.scene, beads.scene);
    assert_eq!(
        (quick.time.end, &quick.time.outputs[..]),
        (10.0, &[0.0, 5.0, 10.0][..])
    );

    // The schemas take what `load` takes.
    for (schema, file) in [
        (
            contracts::schema_study(),
            "vessels_10_ged_beads_10s.study.json",
        ),
        (contracts::schema_study(), "vessels_10_ged_beads.study.json"),
        (contracts::schema_scene(), "vessels_10_ged_beads.scene.json"),
        (contracts::schema_study(), "vessels_10_ged_trees.study.json"),
        (contracts::schema_scene(), "vessels_10_ged_trees.scene.json"),
    ] {
        let doc = voxel_json(file);
        assert!(
            jsonschema::validator_for(&schema).unwrap().is_valid(&doc),
            "schema refuses {file}"
        );
    }
}

#[test]
fn a_voxels_scene_round_trips_and_leaves_the_default_carving_out() {
    let (_, scene) = voxel_study("vessels_10_ged_trees.study.json");
    let text = serde_json::to_string(&scene.mesh).unwrap();
    assert!(text.contains(r#""format":"voxels""#), "{text}");
    assert!(!text.contains("carve_lumen"), "{text}");
    let back: MeshSource = serde_json::from_str(&text).unwrap();
    assert_eq!(back, scene.mesh);

    let mut value = voxel_json("vessels_10_ged_trees.scene.json");
    value["mesh"]["carve_lumen"] = false.into();
    let scene = Scene::from_value(value, &voxels_dir().join("x.scene.json")).unwrap();
    assert!(!voxel_spec_of(&scene).carve_lumen);
    let text = serde_json::to_string(&scene.mesh).unwrap();
    assert!(text.contains(r#""carve_lumen":false"#), "{text}");
}

#[test]
fn beads_mode_refuses_carving_the_lumen() {
    let mut value = voxel_json("vessels_10_ged_beads.scene.json");
    value["mesh"]["carve_lumen"] = true.into();
    let error = Scene::from_value(value, &voxels_dir().join("x.scene.json"))
        .unwrap_err()
        .to_string();
    assert!(error.contains("carve_lumen"), "{error}");
    assert!(error.contains("beads"), "{error}");
}

#[test]
fn each_terminal_mode_takes_only_its_own_radius() {
    let origin = voxels_dir().join("x.scene.json");
    let mut value = voxel_json("vessels_10_ged_beads.scene.json");
    value["mesh"]["terminal_ball_um"] = 1200.0.into();
    let error = Scene::from_value(value, &origin).unwrap_err().to_string();
    assert!(error.contains("terminal_ball_um"), "{error}");

    let mut value = voxel_json("vessels_10_ged_trees.scene.json");
    value["mesh"]["bead_um"] = 1200.0.into();
    let error = Scene::from_value(value, &origin).unwrap_err().to_string();
    assert!(error.contains("bead_um"), "{error}");

    let mut value = voxel_json("vessels_10_ged_trees.scene.json");
    value["mesh"]
        .as_object_mut()
        .unwrap()
        .remove("terminal_ball_um");
    let error = Scene::from_value(value, &origin).unwrap_err().to_string();
    assert!(error.contains("terminal_ball_um"), "{error}");
}

#[test]
fn voxel_bounds_not_a_multiple_of_the_voxel_size_are_refused_at_load() {
    let mut value = voxel_json("vessels_10_ged_beads.scene.json");
    value["mesh"]["voxel_um"] = 300.0.into();
    let error = Scene::from_value(value, &voxels_dir().join("x.scene.json"))
        .unwrap_err()
        .to_string();
    assert!(error.contains("100000"), "{error}");
    assert!(error.contains("300"), "{error}");
}

#[test]
fn a_voxels_scene_of_dimension_2_is_refused() {
    let mut value = voxel_json("vessels_10_ged_beads.scene.json");
    value["dimension"] = 2.into();
    let error = Scene::from_value(value, &voxels_dir().join("x.scene.json"))
        .unwrap_err()
        .to_string();
    assert!(error.contains("voxels"), "{error}");
    assert!(error.contains('2'), "{error}");
}

#[test]
fn trees_mode_needs_a_v_root_pressure() {
    let (mut study, scene) = voxel_study("vessels_10_ged_trees.study.json");
    let perfusion = study.perfusion.as_mut().unwrap();
    perfusion.boundaries.retain(|b| b.tag != "V_root");
    perfusion.boundaries.push(contracts::PressureBoundary {
        tag: "A_root".into(),
        pressure: 939.7,
    });
    let error = check_voxels(&study, &scene).unwrap_err().to_string();
    assert!(error.contains("V_root"), "{error}");
}

#[test]
fn beads_mode_needs_the_pressure_of_every_bead_tag() {
    let (mut study, scene) = voxel_study("vessels_10_ged_beads.study.json");
    let perfusion = study.perfusion.as_mut().unwrap();
    perfusion.boundaries.retain(|b| b.tag != "P_terminal");
    let error = check_voxels(&study, &scene).unwrap_err().to_string();
    assert!(error.contains("P_terminal"), "{error}");
}

#[test]
fn a_voxel_study_names_only_the_tags_of_its_terminal_mode() {
    // The bead tags mean nothing to a trees scene, and the other way round.
    let (beads, _) = voxel_study("vessels_10_ged_beads.study.json");
    let (_, trees_scene) = voxel_study("vessels_10_ged_trees.study.json");
    let error = check_voxels(&beads, &trees_scene).unwrap_err().to_string();
    assert!(error.contains("A_terminal"), "{error}");
    assert!(error.contains("V_root"), "{error}");
}

#[test]
fn a_voxel_study_refuses_fields_the_transport_does_not_take() {
    // The transport carries a field in the blood alone, of constant coefficients: the study is
    // refused before a run reads its vessel set.
    let (study, scene) = voxel_study("vessels_10_ged_beads.study.json");
    check_voxels(&study, &scene).unwrap();
    let table = serde_json::json!({"map": "x", "points": [[0.0, 0.1], [1.0, 0.2]]});
    let cases: [(&str, serde_json::Value, &str); 6] = [
        (
            "decay",
            0.1.into(),
            "decay 0.1: the voxel transport carries the field without",
        ),
        (
            "source",
            1.0.into(),
            "source 1: the voxel transport carries the field without",
        ),
        ("porosity", 1.5.into(), "must be in (0, 1], got 1.5"),
        (
            "porosity",
            table,
            "porosity: the voxel engine takes a constant, not a table",
        ),
        (
            "initial",
            (-1.0).into(),
            "initial must be finite and >= 0, got -1",
        ),
        (
            "boundaries",
            serde_json::json!([{"tag": "A_terminal", "flux": 1.0}]),
            "not a flux",
        ),
    ];
    for (key, value, needle) in cases {
        let mut doc = serde_json::to_value(&study).unwrap();
        doc["fields"][0][key] = value;
        let changed = Study::from_value(doc, &voxels_dir().join("x.study.json")).unwrap();
        let error = check_voxels(&changed, &scene).unwrap_err().to_string();
        assert!(error.contains("field 'ged'"), "{key}: {error}");
        assert!(error.contains(needle), "{key}: {error}");
    }
    // A field named as an array of the store's vessel pieces, whose `vessels/<field>` would sit
    // among them: refused here, the same names the store's attributes refuse.
    for name in contracts::VESSEL_ARRAYS {
        let mut doc = serde_json::to_value(&study).unwrap();
        doc["fields"][0]["id"] = name.into();
        let changed = Study::from_value(doc, &voxels_dir().join("x.study.json")).unwrap();
        let error = check_voxels(&changed, &scene).unwrap_err().to_string();
        assert!(error.contains(&format!("field '{name}'")), "{error}");
        assert!(error.contains("vessel pieces"), "{error}");
    }
}

#[test]
fn a_voxel_study_caps_the_curve_times_of_its_totals() {
    // A million curve times at most over `time.end` (300 s), the end among them: the least
    // step the refusal names passes, 3e-4 s (a million and one) and 2e-4 s are refused as the
    // study loads.
    let (study, scene) = voxel_study("vessels_10_ged_trees.study.json");
    let with = |curve_dt: f64| {
        let mut doc = serde_json::to_value(&study).unwrap();
        doc["voxel"] = serde_json::json!({"curve_dt": curve_dt});
        Study::from_value(doc, &voxels_dir().join("x.study.json"))
    };
    check_voxels(&with(300.0 / 999_999.0).unwrap(), &scene).unwrap();
    assert!(with(3e-4).is_err());
    let error = with(2e-4).unwrap_err().to_string();
    assert!(error.contains("voxel.curve_dt 0.0002 s"), "{error}");
    assert!(
        error.contains(&contracts::CURVE_TIMES_LIMIT.to_string()),
        "{error}"
    );
    assert!(error.contains("at least 3.00000300000"), "{error}");
    // Without `voxel` the default step of 1 s, against a `time.end` of 2e6 s.
    let mut doc = serde_json::to_value(&study).unwrap();
    doc.as_object_mut().unwrap().remove("voxel");
    doc["time"]["end"] = 2e6.into();
    doc["time"]["outputs"] = serde_json::json!([0.0, 2e6]);
    let long = Study::from_value(doc, &voxels_dir().join("x.study.json")).unwrap();
    let error = check_voxels(&long, &scene).unwrap_err().to_string();
    assert!(error.contains("voxel.curve_dt 1 s"), "{error}");
}

#[test]
fn an_inflow_table_names_a_field_and_an_inflow_tag() {
    let (mut study, scene) = voxel_study("vessels_10_ged_trees.study.json");
    let options = study.voxel.get_or_insert_with(VoxelOptions::default);
    options.inflow = vec![Inflow {
        tag: "A_root".into(),
        field: "ged".into(),
        points: vec![[0.0, 0.0], [10.0, 1.0]],
    }];
    check_voxels(&study, &scene).unwrap();

    // The draining tree takes no inflow.
    study.voxel.as_mut().unwrap().inflow[0].tag = "V_root".into();
    let error = check_voxels(&study, &scene).unwrap_err().to_string();
    assert!(error.contains("V_root"), "{error}");

    let mut value = serde_json::to_value(&study).unwrap();
    value["voxel"]["inflow"][0]["tag"] = "A_root".into();
    value["voxel"]["inflow"][0]["field"] = "bilirubin".into();
    let error = Study::from_value(value, &voxels_dir().join("x.study.json"))
        .unwrap_err()
        .to_string();
    assert!(error.contains("bilirubin"), "{error}");
}

#[test]
fn inflow_times_must_increase_strictly() {
    let (study, _) = voxel_study("vessels_10_ged_trees.study.json");
    let mut value = serde_json::to_value(&study).unwrap();
    value["voxel"] = serde_json::json!({
        "inflow": [{"tag": "A_root", "field": "ged", "points": [[0, 0], [5, 1], [5, 0]]}]
    });
    let error = Study::from_value(value, &voxels_dir().join("x.study.json"))
        .unwrap_err()
        .to_string();
    assert!(error.contains("voxel.inflow"), "{error}");
    assert!(error.contains("increasing"), "{error}");
}

#[test]
fn voxel_options_take_their_defaults() {
    let options: VoxelOptions = serde_json::from_str("{}").unwrap();
    assert_eq!(options.precision, Precision::Single);
    assert_eq!(options.curve_dt, None);
    assert!(options.inflow.is_empty());
    assert!(options.images.is_empty());
    assert_eq!(options, VoxelOptions::default());
    let options: VoxelOptions = serde_json::from_str(r#"{"precision": "double"}"#).unwrap();
    assert_eq!(options.precision, Precision::Double);
}

#[test]
fn voxel_options_are_checked_at_load() {
    let (study, _) = voxel_study("vessels_10_ged_beads.study.json");
    for (options, named) in [
        (serde_json::json!({"curve_dt": 0}), "voxel.curve_dt"),
        (
            serde_json::json!({"images": [{"times": [0, 7]}]}),
            "voxel.images[0]",
        ),
    ] {
        let mut value = serde_json::to_value(&study).unwrap();
        value["voxel"] = options.clone();
        let error = Study::from_value(value, &voxels_dir().join("x.study.json"))
            .unwrap_err()
            .to_string();
        assert!(error.contains(named), "{options}: {error}");
    }
}

#[test]
fn a_voxel_study_step_must_be_finite_and_positive() {
    // The transport steps with `time.dt`, which the study's checks refuse where it is no step:
    // 0 and -1 as the study loads, NaN (which JSON cannot spell) as a study changed in code.
    let (study, _) = voxel_study("vessels_10_ged_beads.study.json");
    for dt in [0.0, -1.0] {
        let mut value = serde_json::to_value(&study).unwrap();
        value["time"]["dt"] = serde_json::json!(dt);
        let error = Study::from_value(value, &voxels_dir().join("x.study.json"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("time.dt"), "{dt}: {error}");
    }
    let mut time = study.time.clone();
    time.dt = f64::NAN;
    let error = time.validate().unwrap_err().to_string();
    assert!(error.contains("time.dt"), "NaN: {error}");
}

#[test]
fn the_multirate_keys_are_refused() {
    // `voxel.cfl` and `voxel.levels_max` of the explicit multirate transport are gone: unknown
    // fields, refused by name.
    let (study, _) = voxel_study("vessels_10_ged_beads.study.json");
    for (key, value) in [("cfl", 0.45), ("levels_max", 24.0)] {
        let mut study_value = serde_json::to_value(&study).unwrap();
        study_value["voxel"] = serde_json::json!({ key: value });
        let error = Study::from_value(study_value, &voxels_dir().join("x.study.json"))
            .unwrap_err()
            .to_string();
        assert!(error.contains(key), "{key}: {error}");
        assert!(error.contains("unknown field"), "{key}: {error}");
    }
}

#[test]
fn fem_run_refuses_a_voxel_scene_and_voxel_options() {
    // Voxel options on a scene the finite elements run.
    let mut study = Study::load(data("study-minimal.json")).unwrap();
    let scene = Scene::load(data("scene-lobules.json")).unwrap();
    assert!(matches!(scene.mesh, MeshSource::Lobules(_)));
    check_fem(&study, &scene).unwrap();
    study.voxel = Some(VoxelOptions::default());
    let error = check_fem(&study, &scene).unwrap_err().to_string();
    assert!(error.contains("voxel"), "{error}");
    // The voxel engine runs a lobules scene only with its voxel edge.
    let error = check_voxels(&study, &scene).unwrap_err().to_string();
    assert!(error.contains("voxel.voxel_um"), "{error}");
    // On a scene of the finite elements it says how to run there: leave voxel out.
    let scene = Scene::load(data("scene-minimal.json")).unwrap();
    let error = check_voxels(&study, &scene).unwrap_err().to_string();
    assert!(
        error.ends_with(
            "this scene is gmsh: the study's voxel options name no voxel grid; leave voxel out to \
             run it on the finite elements"
        ),
        "{error}"
    );

    // A voxel scene, with or without the options.
    let (mut study, scene) = voxel_study("vessels_10_ged_beads.study.json");
    let error = check_fem(&study, &scene).unwrap_err().to_string();
    assert!(error.contains("voxel"), "{error}");
    study.voxel = Some(VoxelOptions::default());
    let error = check_fem(&study, &scene).unwrap_err().to_string();
    assert!(error.contains("voxel"), "{error}");
}

#[test]
fn grid_dims_take_exact_floating_multiples() {
    let box_um = [[0.0; 3], [100000.0, 100000.0, 20000.0]];
    assert_eq!(grid_dims(box_um, 400.0).unwrap(), [250, 250, 50]);
    // 0.3 / 0.1 is 2.9999999999999996 in floating point: three voxels, not a refusal.
    assert_eq!(grid_dims([[0.0; 3], [0.3; 3]], 0.1).unwrap(), [3, 3, 3]);
}

#[test]
fn grid_dims_refuse_a_voxel_count_beyond_usize() {
    // One axis alone past what a usize counts.
    let error = grid_dims([[0.0; 3], [1e30, 1.0, 1.0]], 1.0)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("on x") && error.contains("1000000000000000000000000000000"),
        "{error}"
    );
    // Each axis fits, their product does not.
    let error = grid_dims([[0.0; 3], [1e7; 3]], 1.0)
        .unwrap_err()
        .to_string();
    assert!(error.contains("10000000 x 10000000 x 10000000"), "{error}");
}

#[test]
fn grid_dims_refuse_bounds_that_are_not_finite_or_not_ordered() {
    let error = grid_dims([[0.0, f64::NAN, 0.0], [400.0; 3]], 100.0)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("finite") && error.contains("on y") && error.contains("NaN"),
        "{error}"
    );
    let error = grid_dims([[0.0; 3], [400.0, 400.0, f64::INFINITY]], 100.0)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("finite") && error.contains("on z") && error.contains("inf"),
        "{error}"
    );
    let error = grid_dims([[500.0, 0.0, 0.0], [400.0; 3]], 100.0)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("on x") && error.contains("500") && error.contains("400"),
        "{error}"
    );
    assert!(error.contains("lower corner"), "{error}");
}

/// The trees study and its scene, with the study as JSON to vary one field at a time.
fn trees_study_json() -> (serde_json::Value, Scene) {
    let (study, scene) = voxel_study("vessels_10_ged_trees.study.json");
    (serde_json::to_value(&study).unwrap(), scene)
}

/// `check_voxels` of the study `value` against `scene`, as `Study::from_value` loads it.
fn check_voxels_json(value: serde_json::Value, scene: &Scene) -> Result<(), ContractError> {
    let study = Study::from_value(value, &voxels_dir().join("x.study.json"))?;
    check_voxels(&study, scene)
}

#[test]
fn a_flux_boundary_on_an_inflow_tag_is_refused() {
    let (mut value, scene) = trees_study_json();
    value["fields"][0]["boundaries"][0] = serde_json::json!({"tag": "A_root", "flux": 1.0});
    let error = check_voxels_json(value, &scene).unwrap_err().to_string();
    assert!(
        error.contains("A_root") && error.contains("flux"),
        "{error}"
    );
}

#[test]
fn a_field_boundary_on_the_draining_tag_is_refused() {
    let (mut value, scene) = trees_study_json();
    value["fields"][0]["boundaries"][0] = serde_json::json!({"tag": "V_root", "dirichlet": 0.5});
    let error = check_voxels_json(value, &scene).unwrap_err().to_string();
    assert!(
        error.contains("field 'ged'") && error.contains("V_root"),
        "{error}"
    );
    assert!(error.contains("A_root, P_root"), "{error}");
}

#[test]
fn a_second_inflow_table_for_the_same_tag_and_field_is_refused() {
    let (mut value, scene) = trees_study_json();
    let table = serde_json::json!({"tag": "A_root", "field": "ged", "points": [[0, 1]]});
    value["voxel"] = serde_json::json!({"inflow": [table.clone(), table]});
    let error = check_voxels_json(value, &scene).unwrap_err().to_string();
    assert!(
        error.contains("voxel.inflow[1]") && error.contains("second table"),
        "{error}"
    );
}

#[test]
fn a_negative_inflow_concentration_is_refused() {
    // The non-finite ones cannot come from JSON; the unit tests of `voxel.rs` cover them.
    let (mut value, scene) = trees_study_json();
    value["voxel"] = serde_json::json!({
        "inflow": [{"tag": "A_root", "field": "ged", "points": [[0, 0.5], [10, -0.5]]}]
    });
    let error = check_voxels_json(value, &scene).unwrap_err().to_string();
    assert!(error.contains("voxel.inflow[0]"), "{error}");
    assert!(
        error.contains("concentration >= 0") && error.contains("-0.5"),
        "{error}"
    );
}

/// `voxel.images` names output times of the study, strictly increasing, levels of the grid and
/// images the run makes: each refused naming its entry.
#[test]
fn voxel_images_name_output_times_and_levels_of_the_grid() {
    // The trees scene at 20 um: 5000 x 5000 x 1000 voxels, 8 levels (0 to 7).
    let (value, mut scene) = trees_study_json();
    let MeshSource::Voxels(spec) = &mut scene.mesh else {
        panic!("a voxels scene");
    };
    spec.voxel_um = 20.0;
    assert_eq!(level_dims(spec.dims().unwrap()).len(), 8);
    let with = |images: serde_json::Value| {
        let mut value = value.clone();
        value["voxel"] = serde_json::json!({ "images": images });
        check_voxels_json(value, &scene)
    };
    with(serde_json::json!([
        {"images": ["ged"], "times": [0, 15, 300], "level": 7},
        {"times": [0]},
    ]))
    .unwrap();
    for (entry, says) in [
        (
            serde_json::json!({"times": [0, 7]}),
            "7 is not one of time.outputs",
        ),
        (serde_json::json!({"times": [30, 15]}), "15 after 30"),
        (serde_json::json!({"level": 9}), "coarsest level 7"),
        (serde_json::json!({"images": ["mir"]}), "'mir' is no image"),
    ] {
        let error = with(serde_json::json!([entry])).unwrap_err().to_string();
        assert!(
            error.contains("voxel.images[0]") && error.contains(says),
            "{entry}: {error}"
        );
    }
    // An entry takes no other key.
    let error = with(serde_json::json!([{"levels": 1}]))
        .unwrap_err()
        .to_string();
    assert!(error.contains("levels"), "{error}");
}

/// An entry of `voxel.images` with an empty list of images or of times would select no image at
/// any time: refused naming the entry and its list (absent is every image, every output time).
#[test]
fn an_empty_list_of_voxel_images_is_refused_naming_its_entry() {
    let (value, scene) = trees_study_json();
    let with = |images: serde_json::Value| {
        let mut value = value.clone();
        value["voxel"] = serde_json::json!({ "images": images });
        check_voxels_json(value, &scene)
    };
    for (entries, says) in [
        (
            serde_json::json!([{"times": []}]),
            "voxel.images[0].times must not be empty",
        ),
        (
            serde_json::json!([{"level": 1}, {"images": [], "times": [0]}]),
            "voxel.images[1].images must not be empty",
        ),
    ] {
        let error = with(entries.clone()).unwrap_err().to_string();
        assert!(error.contains(says), "{entries}: {error}");
        assert!(error.contains("select no image"), "{entries}: {error}");
    }
    // The schema says so too.
    let schema: serde_json::Value =
        serde_json::from_str(include_str!("../../../schemas/study-1.schema.json")).unwrap();
    let output = &schema["$defs"]["ImageOutput"]["properties"];
    for list in ["images", "times"] {
        assert_eq!(output[list]["minItems"], 1, "{list}: {}", output[list]);
    }
}

/// The images `mri`, `ct` and `cells.<state>` are the run's only with their protocol or cells.
#[test]
fn an_mri_image_without_the_protocol_is_refused() {
    for name in ["mri", "ct", "cells.ged"] {
        let error = observation_err(serde_json::json!({"images": [{"images": [name]}]}));
        assert!(
            error.contains("voxel.images[0]") && error.contains(&format!("'{name}' is no image")),
            "{name}: {error}"
        );
    }
    let (value, scene) = observation_study_json(serde_json::json!({
        "mri": {}, "images": [{"images": ["mri", "ged"], "level": 1}]
    }));
    check_voxels_json(value, &scene).unwrap();
    let mut value = serde_json::to_value(voxel_cells_study()).unwrap();
    value["voxel"] = serde_json::json!({"images": [{"images": ["cells.ged"]}]});
    let (_, scene) = voxel_study("vessels_10_ged_beads.study.json");
    check_voxels_json(value, &scene).unwrap();
}

#[test]
fn a_perfusion_tag_of_the_other_terminal_mode_is_refused() {
    // A bead tag on a trees scene.
    let (mut study, scene) = voxel_study("vessels_10_ged_trees.study.json");
    (study.perfusion.as_mut().unwrap().boundaries).push(contracts::PressureBoundary {
        tag: "A_terminal".into(),
        pressure: 939.7,
    });
    let error = check_voxels(&study, &scene).unwrap_err().to_string();
    assert!(
        error.contains("'A_terminal'") && error.contains("\"trees\""),
        "{error}"
    );

    // A root tag on a beads scene.
    let (mut study, scene) = voxel_study("vessels_10_ged_beads.study.json");
    (study.perfusion.as_mut().unwrap().boundaries).push(contracts::PressureBoundary {
        tag: "V_root".into(),
        pressure: 540.4,
    });
    let error = check_voxels(&study, &scene).unwrap_err().to_string();
    assert!(
        error.contains("'V_root'") && error.contains("\"beads\""),
        "{error}"
    );
}

#[test]
fn a_study_runs_on_voxels_by_the_raw_json_alone() {
    let dir = std::env::temp_dir().join(format!("contracts-runs-on-voxels-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("scenes")).unwrap();
    let write = |name: &str, value: serde_json::Value| {
        std::fs::write(dir.join(name), value.to_string()).unwrap();
        dir.join(name)
    };
    // The scene resolves against the study's directory; neither file is valid beyond that.
    write(
        "scenes/grid.scene.json",
        serde_json::json!({"mesh": {"format": "voxels"}}),
    );
    write(
        "scenes/mesh.scene.json",
        serde_json::json!({"mesh": {"format": "gmsh"}}),
    );
    let invalid = serde_json::json!({"fields": []});
    let mut voxel = invalid.clone();
    voxel["scene"] = "scenes/grid.scene.json".into();
    assert!(runs_on_voxels(&write("voxel.study.json", voxel)));
    let mut fem = invalid.clone();
    fem["scene"] = "scenes/mesh.scene.json".into();
    assert!(!runs_on_voxels(&write("fem.study.json", fem)));
    let mut missing = invalid.clone();
    missing["scene"] = "scenes/none.scene.json".into();
    assert!(!runs_on_voxels(&write("missing.study.json", missing)));
    assert!(!runs_on_voxels(&write("no-scene.study.json", invalid)));
    std::fs::write(dir.join("broken.study.json"), "{").unwrap();
    assert!(!runs_on_voxels(&dir.join("broken.study.json")));
    assert!(!runs_on_voxels(&dir.join("absent.study.json")));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_study_with_a_voxel_section_runs_on_voxels() {
    let dir = std::env::temp_dir().join(format!("contracts-voxel-section-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, value: serde_json::Value| {
        std::fs::write(dir.join(name), value.to_string()).unwrap();
        dir.join(name)
    };
    write(
        "lobule.scene.json",
        serde_json::json!({"mesh": {"format": "lobules"}}),
    );
    let fem = serde_json::json!({"scene": "lobule.scene.json", "fields": []});
    assert!(!runs_on_voxels(&write("fem.study.json", fem.clone())));
    // Any voxel section, even one that does not load: the voxel engine's loading reports it.
    for section in [
        serde_json::json!({"voxel_um": 5.0}),
        serde_json::json!({}),
        serde_json::json!({"voxel_um": 0}),
    ] {
        let mut voxel = fem.clone();
        voxel["voxel"] = section.clone();
        assert!(
            runs_on_voxels(&write("voxel.study.json", voxel)),
            "{section}"
        );
    }
    // A voxel section on a study without a scene runs on voxels too, which report the scene.
    let lone = serde_json::json!({"voxel": {"voxel_um": 5.0}});
    assert!(runs_on_voxels(&write("lone.study.json", lone)));
    // `null` is no section.
    let mut null = fem.clone();
    null["voxel"] = serde_json::Value::Null;
    assert!(!runs_on_voxels(&write("null.study.json", null)));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The directory of the lobule studies.
fn lobules_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/lobules")
}

/// The lobule study `name` of `testdata/studies/lobules` and its scene, both as loaded.
fn lobule_study(name: &str) -> (Study, Scene) {
    let study = Study::load(lobules_dir().join(name)).unwrap();
    let scene = Scene::load(&study.scene).unwrap();
    (study, scene)
}

/// The error of mapping the SPT lobule study at 5 um after `change`.
fn lobule_mapping_err(change: impl FnOnce(&mut Study)) -> String {
    let (mut study, scene) = lobule_study("spt_batched.study.json");
    change(&mut study);
    lobule_voxel_study(&study, &scene, 5.0)
        .unwrap_err()
        .to_string()
}

#[test]
fn the_spt_lobule_study_maps_with_its_differences_listed() {
    let (study, scene) = lobule_study("spt_batched.study.json");
    let mapping = lobule_voxel_study(&study, &scene, 5.0).unwrap();
    let keys: Vec<&str> = (mapping.differences.iter())
        .map(|d| d.key.as_str())
        .collect();
    assert_eq!(
        keys,
        [
            "perfusion",
            "mesh",
            "cells.solver",
            "cells.outputs",
            "solver"
        ]
    );
    let perfusion = &mapping.differences[0];
    assert!(
        perfusion.fem.contains("0.0156") && perfusion.fem.contains("0.0175"),
        "{perfusion:?}"
    );
    assert!(perfusion.voxel.contains("0.0175"), "{perfusion:?}");
    assert!(perfusion.why.contains("11 %"), "{perfusion:?}");
    let mesh = &mapping.differences[1];
    assert!(
        mesh.fem.contains("5 um")
            && mesh.fem.contains("20 um")
            && mesh.fem.contains("1 uniform refinement"),
        "{mesh:?}"
    );
    // A 2D lobule's voxels are a layer one voxel thick: its amounts and flows are per that
    // layer, not per um as the finite elements' are.
    assert_eq!(
        mesh.voxel,
        "a grid of voxels of 5 um, one voxel thick, each holding its tissue fraction; its \
         amounts and flows are those of a layer 5 um thick (mM um^3, um^3/s): over 5 they are \
         the finite elements' per um (mM um^2, um^2/s)"
    );
    assert!(
        mapping.differences[2].fem.contains("batched")
            && mapping.differences[2].voxel.contains("Rodas3"),
        "{:?}",
        mapping.differences[2]
    );
    // The FEM computes the model's outputs, the voxel engine does not: listed, and cleared in
    // the mapped study, so its run does not report them as not run.
    let outputs = &mapping.differences[3];
    assert!(outputs.fem.contains("protein"), "{outputs:?}");
    // The cells' default rtol of 1e-6 is below what single holds: the mapping runs in double, and
    // says so beside the tolerances, which are the engine's own constants.
    let solver = &mapping.differences[4];
    assert!(solver.fem.contains("1e-6"), "{solver:?}");
    for part in [
        format!("relative residual of {:e}", contracts::PERFUSION_RTOL),
        format!("{:e} in double", contracts::DIFFUSION_RTOL_DOUBLE),
        format!("{:e} in single", contracts::DIFFUSION_RTOL_SINGLE),
        "voxel.precision double".to_string(),
    ] {
        assert!(solver.voxel.contains(&part), "{part}: {solver:?}");
    }
    for d in &mapping.differences {
        assert!(!d.why.is_empty(), "{d:?}");
    }

    let mapped = &mapping.study;
    let voxel = mapped.voxel.as_ref().unwrap();
    assert_eq!(voxel.voxel_um, Some(5.0));
    assert_eq!(voxel.precision, Precision::Double);
    let perfusion = mapped.perfusion.as_ref().unwrap();
    assert_eq!(perfusion.k_along, None);
    assert_eq!(perfusion.direction, None);
    assert_eq!(perfusion.k_across, Coefficient::Constant(0.0175));
    // What only the finite elements read is dropped; the rest is the study's.
    assert_eq!(mapped.mesh, contracts::MeshOptions::default());
    assert_eq!(mapped.solver, contracts::SolverOptions::default());
    assert_eq!(mapped.fields, study.fields);
    // The cells' solver and outputs are the finite elements': listed, and their defaults in the
    // mapped study, so its run does not report them again as not run.
    let mut cells = study.cells.clone().unwrap();
    cells.outputs.clear();
    cells.solver = contracts::CellSolverKind::Batched;
    assert_eq!(mapped.cells, Some(cells));
    // With cells, the curve times are the ends of the split steps, as the engine's default.
    assert_eq!(voxel.curve_dt, None);
    assert_eq!(mapped.time, study.time);
    // The mapped study is one the voxel engine takes, its zonated parameters included.
    check_voxels(mapped, &scene).unwrap();
    // The finite elements run the study as it is, the comparison its isotropic variant.
    let isotropic = isotropic_study(&study);
    assert_eq!(isotropic.perfusion.as_ref(), Some(perfusion));
    assert_eq!(isotropic.mesh, study.mesh);
    assert_eq!(isotropic.voxel, None);
    check_fem(&isotropic, &scene).unwrap();

    // Without the model's outputs, four differences.
    let mut quiet = study.clone();
    quiet.cells.as_mut().unwrap().outputs.clear();
    let mapping = lobule_voxel_study(&quiet, &scene, 5.0).unwrap();
    let keys: Vec<&str> = (mapping.differences.iter())
        .map(|d| d.key.as_str())
        .collect();
    assert_eq!(keys, ["perfusion", "mesh", "cells.solver", "solver"]);
}

#[test]
fn a_lobule_study_without_cells_maps_its_curve_times_to_its_steps() {
    // Without cells the voxel engine's totals default to a curve time a second, each a stop of
    // the transport: a study of 10 s steps would take ten steps of 1 s each. The mapping takes
    // the study's step instead, as the finite elements' courses have a point a step.
    let (mut study, scene) = lobule_study("spt_batched.study.json");
    study.cells = None;
    study.time.dt = 10.0;
    let mapping = lobule_voxel_study(&study, &scene, 5.0).unwrap();
    let voxel = mapping.study.voxel.as_ref().unwrap();
    assert_eq!(voxel.curve_dt, Some(10.0));
    assert_eq!(mapping.study.curve_dt(), 10.0);
}

#[test]
fn the_mapping_runs_in_single_where_the_cells_tolerance_allows_and_says_so() {
    let (mut study, scene) = lobule_study("spt_batched.study.json");
    study.cells.as_mut().unwrap().rtol = contracts::SINGLE_CELLS_RTOL_MIN;
    let mapping = lobule_voxel_study(&study, &scene, 5.0).unwrap();
    let voxel = mapping.study.voxel.as_ref().unwrap();
    assert_eq!(voxel.precision, Precision::Single);
    let solver = (mapping.differences.iter())
        .find(|d| d.key == "solver")
        .unwrap();
    assert!(
        solver.voxel.contains("voxel.precision single"),
        "{solver:?}"
    );
    assert!(solver.fem.contains("double"), "{solver:?}");
    // Without cells, single too.
    study.cells = None;
    let mapping = lobule_voxel_study(&study, &scene, 5.0).unwrap();
    let voxel = mapping.study.voxel.as_ref().unwrap();
    assert_eq!(voxel.precision, Precision::Single);
}

#[test]
fn the_mapping_drops_and_lists_what_only_the_fem_reads() {
    let (mut study, scene) = lobule_study("spt_batched.study.json");
    study.result = Some(contracts::ResultOptions {
        raster: Some(contracts::RasterOptions {
            um_per_px: 2.0,
            origin_um: None,
            levels: 3,
        }),
    });
    let isotropic = isotropic_study(&study);
    let mapping = lobule_voxel_study(&isotropic, &scene, 10.0).unwrap();
    let keys: Vec<&str> = (mapping.differences.iter())
        .map(|d| d.key.as_str())
        .collect();
    // An isotropic study differs in no perfusion.
    assert_eq!(
        keys,
        [
            "mesh",
            "cells.solver",
            "cells.outputs",
            "solver",
            "result.raster"
        ]
    );
    assert!(
        mapping.differences[4].fem.contains("2 um"),
        "{:?}",
        mapping.differences[4]
    );
    assert_eq!(mapping.study.result, None);
    assert_eq!(mapping.study.voxel.as_ref().unwrap().voxel_um, Some(10.0));
}

#[test]
fn the_mapping_refuses_what_has_no_voxel_counterpart_naming_its_key() {
    let table = Coefficient::Table(Table {
        map: "zonation".into(),
        points: vec![[0.0, 600.0], [1.0, 800.0]],
    });
    type Change = Box<dyn FnOnce(&mut Study)>;
    let cases: Vec<(&str, Change)> = vec![
        ("time.adaptive", Box::new(|s| s.time.adaptive = true)),
        (
            "cells.areas",
            Box::new(|s| s.cells.as_mut().unwrap().areas = Some(vec!["tissue".into()])),
        ),
        (
            "field 'S': decay",
            Box::new(|s| s.fields[0].decay = Coefficient::Constant(0.1)),
        ),
        (
            "field 'P': source",
            Box::new(|s| s.fields[1].source = Coefficient::Constant(0.1)),
        ),
        (
            "field 'S': diffusion",
            Box::new(move |s| s.fields[0].diffusion = table),
        ),
        (
            "voxel",
            Box::new(|s| s.voxel = Some(VoxelOptions::default())),
        ),
    ];
    for (key, change) in cases {
        let error = lobule_mapping_err(change);
        assert!(error.contains(key), "{key}: {error}");
    }
    let (study, scene) = lobule_study("spt_batched.study.json");
    for voxel_um in [0.0, -5.0, f64::NAN, f64::INFINITY] {
        let error = lobule_voxel_study(&study, &scene, voxel_um)
            .unwrap_err()
            .to_string();
        assert!(error.contains("voxel_um"), "{voxel_um}: {error}");
    }
    let (voxels, voxels_scene) = voxel_study("vessels_10_ged_beads.study.json");
    let error = lobule_voxel_study(&voxels, &voxels_scene, 5.0)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("lobules") && error.contains("voxels"),
        "{error}"
    );
}

#[test]
fn a_lobule_study_with_a_flux_boundary_is_refused_naming_it() {
    let error = lobule_mapping_err(|s| {
        s.fields[0].boundaries[0].condition = Condition::Flux { value: 1.0 };
    });
    assert!(
        error.contains("field 'S': boundary 'portal_wall'") && error.contains("flux"),
        "{error}"
    );
}

#[test]
fn a_field_without_a_concentration_at_the_portal_walls_is_refused_naming_it() {
    // Without a dirichlet at the portal walls the voxel engine would hold the field at 0 there, a
    // sink, where the finite elements have a wall without diffusive flux: refused, not mapped.
    let error = lobule_mapping_err(|s| s.fields[1].boundaries.clear());
    assert!(
        error.ends_with(
            "field 'P': no dirichlet on 'portal_wall': the voxel engine holds a field at the \
             portal walls at the concentration given there, which the blood carries in; \
             without one it would hold it at 0, a sink where the finite elements have a wall \
             without diffusive flux"
        ),
        "{error}"
    );
}

#[test]
fn a_dirichlet_on_the_central_wall_is_refused() {
    let error = lobule_mapping_err(|s| {
        s.fields[1].boundaries.push(contracts::BoundarySpec {
            tag: "central_wall".into(),
            condition: Condition::Dirichlet { value: 0.0 },
        });
    });
    assert!(
        error.ends_with(
            "field 'P': boundary 'central_wall': the voxel engine takes a concentration where \
             the blood enters a lobule, at 'portal_wall'"
        ),
        "{error}"
    );
    // So is a table of `voxel.inflow` there, on a study of the voxel engine.
    let (study, scene) = lobule_study("spt_batched.study.json");
    let mut mapped = lobule_voxel_study(&study, &scene, 5.0).unwrap().study;
    mapped.voxel.as_mut().unwrap().inflow = vec![Inflow {
        tag: "central_wall".into(),
        field: "S".into(),
        points: vec![[0.0, 1.0]],
    }];
    let error = check_voxels(&mapped, &scene).unwrap_err().to_string();
    assert!(
        error.contains("voxel.inflow[0]") && error.contains("at 'portal_wall'"),
        "{error}"
    );
}

#[test]
fn a_portal_pressure_not_above_the_central_is_refused() {
    for portal in [0.0, -10.0] {
        let error = lobule_mapping_err(|s| {
            s.perfusion.as_mut().unwrap().boundaries[0].pressure = portal;
        });
        assert!(
            error.contains("perfusion.boundaries")
                && error.contains("'portal_wall'")
                && error.contains("'central_wall'")
                && error.contains("above"),
            "{portal}: {error}"
        );
    }
    let error = lobule_mapping_err(|s| {
        s.perfusion.as_mut().unwrap().boundaries.pop();
    });
    assert!(
        error.contains("perfusion.boundaries") && error.contains("'central_wall'"),
        "{error}"
    );
    let error = lobule_mapping_err(|s| {
        s.perfusion.as_mut().unwrap().boundaries[1].tag = "field_cut".into();
    });
    assert!(error.contains("'field_cut'"), "{error}");
    let error = lobule_mapping_err(|s| s.perfusion = None);
    assert!(error.contains("perfusion"), "{error}");
}

#[test]
fn a_parameter_table_over_another_map_is_refused() {
    let error = lobule_mapping_err(|s| {
        let cells = s.cells.as_mut().unwrap();
        let Coefficient::Table(table) = &mut cells.parameters[1].value else {
            panic!("position is a table");
        };
        table.map = "necrosis".into();
    });
    assert!(
        error.contains("cells.parameters[1] 'position'")
            && error.contains("'necrosis'")
            && error.contains("'zonation'"),
        "{error}"
    );
    let error = lobule_mapping_err(|s| {
        s.cells.as_mut().unwrap().parameters[0].replace = Some(contracts::Replace {
            map: "necrosis".into(),
            above: 0.5,
            value: Coefficient::Constant(1.0),
        });
    });
    assert!(
        error.contains("cells.parameters[0] 'pattern'") && error.contains("'necrosis'"),
        "{error}"
    );
    // A replace over the zonation, with a table over it, maps.
    let (mut study, scene) = lobule_study("spt_batched.study.json");
    study.cells.as_mut().unwrap().parameters[0].replace = Some(contracts::Replace {
        map: "zonation".into(),
        above: 0.5,
        value: Coefficient::Table(Table {
            map: "zonation".into(),
            points: vec![[0.0, 1.0], [1.0, 2.0]],
        }),
    });
    lobule_voxel_study(&study, &scene, 5.0).unwrap();
}

#[test]
fn a_zonated_parameter_on_a_lobule_scene_is_accepted() {
    // The SPT study's tables over the zonation (position, protein_ext), and a replace over it,
    // pass the mapping and the voxel checks unchanged: the voxel engine takes each at the
    // zonation of the voxel's centre.
    let (mut study, scene) = lobule_study("spt_batched.study.json");
    let parameters = &mut study.cells.as_mut().unwrap().parameters;
    parameters[2].replace = Some(contracts::Replace {
        map: "zonation".into(),
        above: 0.5,
        value: Coefficient::Constant(0.75),
    });
    let expected = parameters.clone();
    assert!(matches!(expected[1].value, Coefficient::Table(_)));
    let mapped = lobule_voxel_study(&study, &scene, 10.0).unwrap().study;
    assert_eq!(mapped.cells.as_ref().unwrap().parameters, expected);
    check_voxels(&mapped, &scene).unwrap();
}

#[test]
fn a_voxels_scene_refuses_voxel_um() {
    let (mut study, scene) = voxel_study("vessels_10_ged_beads.study.json");
    check_voxels(&study, &scene).unwrap();
    study
        .voxel
        .get_or_insert_with(VoxelOptions::default)
        .voxel_um = Some(10.0);
    let error = check_voxels(&study, &scene).unwrap_err().to_string();
    assert!(
        error.ends_with("voxel.voxel_um: a voxels scene sets its voxel edge in mesh.voxel_um"),
        "{error}"
    );
}

#[test]
fn a_lobules_scene_on_voxels_needs_voxel_um() {
    let (study, scene) = lobule_study("spt_batched.study.json");
    let mut mapped = lobule_voxel_study(&study, &scene, 5.0).unwrap().study;
    check_voxels(&mapped, &scene).unwrap();
    mapped.voxel.as_mut().unwrap().voxel_um = None;
    let error = check_voxels(&mapped, &scene).unwrap_err().to_string();
    assert!(error.contains("voxel.voxel_um"), "{error}");
    mapped.voxel = None;
    let error = check_voxels(&mapped, &scene).unwrap_err().to_string();
    assert!(error.contains("voxel.voxel_um"), "{error}");
    // As it loads: a voxel edge is finite and above 0.
    for bad in ["0", "-1"] {
        let mut value =
            serde_json::to_value(lobule_voxel_study(&study, &scene, 5.0).unwrap().study).unwrap();
        value["voxel"]["voxel_um"] = serde_json::from_str(bad).unwrap();
        let error = Study::from_value(value, &lobules_dir().join("x.study.json"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("voxel.voxel_um"), "{bad}: {error}");
    }
}

#[test]
fn a_lobules_scene_on_voxels_has_no_bile_and_an_isotropic_tissue() {
    let (study, scene) = lobule_study("spt_batched.study.json");
    let mapped = lobule_voxel_study(&study, &scene, 5.0).unwrap().study;
    let mut bile = mapped.clone();
    bile.bile = Some(
        serde_json::from_value(serde_json::json!({
            "fraction": 0.02, "secretion_per_s": 1e-4, "viscosity": 0.001, "k": 1.0,
            "root_pressure_pa": 0.0
        }))
        .unwrap(),
    );
    let error = check_voxels(&bile, &scene).unwrap_err().to_string();
    assert!(
        error.contains("bile: a lobules scene has no biliary tree"),
        "{error}"
    );
    // `check_voxels` refuses the anisotropic tissue the mapping makes isotropic.
    let mut anisotropic = mapped.clone();
    anisotropic.perfusion = study.perfusion.clone();
    let error = check_voxels(&anisotropic, &scene).unwrap_err().to_string();
    assert!(error.contains("perfusion.direction"), "{error}");
}

/// `check_voxels` of the voxel study `name` with its perfusion changed by `change`: the error.
fn voxel_perfusion_error(name: &str, change: impl FnOnce(&mut serde_json::Value)) -> String {
    let (study, scene) = voxel_study(name);
    let mut value = serde_json::to_value(&study).unwrap();
    change(&mut value["perfusion"]);
    check_voxels_json(value, &scene).unwrap_err().to_string()
}

#[test]
fn check_voxels_refuses_a_perfusion_the_voxel_engine_does_not_run() {
    // What the assembly of the perfusion problem refused only after the vessel set was read:
    // the study and the scene alone tell.
    let trees = "vessels_10_ged_trees.study.json";
    let beads = "vessels_10_ged_beads.study.json";
    let error = voxel_perfusion_error(beads, |p| {
        p["terminal_conductance_total_um3_per_s_pa"] = serde_json::json!({"A": 5.45e7});
    });
    assert!(
        error.contains("perfusion.terminal_conductance_total_um3_per_s_pa")
            && error.contains("beads"),
        "{error}"
    );
    let error = voxel_perfusion_error(trees, |p| {
        p["k_along"] = serde_json::json!(200.0);
        p["direction"] = serde_json::json!({"map": "m", "g0": 1.0});
    });
    assert!(error.contains("perfusion.direction"), "{error}");
    let error = voxel_perfusion_error(trees, |p| {
        p["k_across"] = serde_json::json!({"map": "m", "points": [[0.0, 1.0], [1.0, 2.0]]});
    });
    assert!(
        error.contains("perfusion.k_across") && error.contains("constant"),
        "{error}"
    );

    let (study, scene) = voxel_study(trees);
    let mut spec = voxel_spec_of(&scene).clone();
    spec.terminal_ball_um = Some(0.5 * spec.voxel_um);
    let error = contracts::check_voxel_perfusion(&spec, study.perfusion.as_ref().unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("mesh.terminal_ball_um") && error.contains("smaller than mesh.voxel_um"),
        "{error}"
    );
}

#[test]
fn a_transport_writes_its_diffusion_or_null_where_nothing_diffuses() {
    // A field that nothing diffuses has no implicit diffusion: `null`, which reads back as
    // `None`; a diffusing field's diffusion names its preconditioner in snake case.
    let transport = contracts::VoxelTransportSummary {
        field: "ged".into(),
        phase: contracts::Phase::Blood,
        dt: 0.25,
        diffusion: None,
        steps: 4,
        depth: 1,
        well_links: None,
        order: contracts::VoxelSweepOrder::TreesApart,
        courant: 0.5,
        residual: 0.0,
        timings: contracts::VoxelTransportTimings {
            plan: 0.0,
            steps: 0.0,
            output: 0.0,
        },
    };
    let value = serde_json::to_value(&transport).unwrap();
    assert_eq!(value["diffusion"], serde_json::Value::Null);
    let back: contracts::VoxelTransportSummary = serde_json::from_value(value).unwrap();
    assert_eq!(back, transport);
    for (preconditioner, named) in [
        (contracts::VoxelPreconditioner::Jacobi, "jacobi"),
        (contracts::VoxelPreconditioner::VCycle, "v_cycle"),
    ] {
        let diffusing = contracts::VoxelTransportSummary {
            diffusion: Some(contracts::VoxelDiffusionSummary {
                kappa: 280.0,
                preconditioner,
                iterations_max: 9,
                iterations_mean: 7.5,
            }),
            ..transport.clone()
        };
        let value = serde_json::to_value(&diffusing).unwrap();
        assert_eq!(value["diffusion"]["preconditioner"], named);
        assert_eq!(value["diffusion"]["kappa"], 280.0);
        let back: contracts::VoxelTransportSummary = serde_json::from_value(value).unwrap();
        assert_eq!(back, diffusing);
    }
}

#[test]
fn a_transport_names_how_its_sweep_came_by_the_well_links() {
    // The well links of a sweep on a CUDA device: `table` or `bins`, `null` on the CPU and
    // without wells; each reads back.
    let transport = contracts::VoxelTransportSummary {
        field: "ged".into(),
        phase: contracts::Phase::Blood,
        dt: 0.25,
        diffusion: None,
        steps: 4,
        depth: 1,
        well_links: None,
        order: contracts::VoxelSweepOrder::TreesApart,
        courant: 0.5,
        residual: 0.0,
        timings: contracts::VoxelTransportTimings {
            plan: 0.0,
            steps: 0.0,
            output: 0.0,
        },
    };
    for (links, named) in [
        (None, serde_json::Value::Null),
        (Some(contracts::VoxelWellLinks::Table), "table".into()),
        (Some(contracts::VoxelWellLinks::Bins), "bins".into()),
    ] {
        let transport = contracts::VoxelTransportSummary {
            well_links: links,
            ..transport.clone()
        };
        let value = serde_json::to_value(&transport).unwrap();
        assert_eq!(value["well_links"], named);
        let back: contracts::VoxelTransportSummary = serde_json::from_value(value).unwrap();
        assert_eq!(back, transport);
    }
}

#[test]
fn a_transport_names_how_its_sweep_ordered_the_trees() {
    // The order of the sweep: `trees_apart` or `chain` (the fallback where a link runs against
    // the trees apart); each reads back, and a summary without it is refused.
    let transport = contracts::VoxelTransportSummary {
        field: "ged".into(),
        phase: contracts::Phase::Blood,
        dt: 0.25,
        diffusion: None,
        steps: 4,
        depth: 1,
        well_links: None,
        order: contracts::VoxelSweepOrder::TreesApart,
        courant: 0.5,
        residual: 0.0,
        timings: contracts::VoxelTransportTimings {
            plan: 0.0,
            steps: 0.0,
            output: 0.0,
        },
    };
    for (order, named) in [
        (contracts::VoxelSweepOrder::TreesApart, "trees_apart"),
        (contracts::VoxelSweepOrder::Chain, "chain"),
    ] {
        let transport = contracts::VoxelTransportSummary {
            order,
            ..transport.clone()
        };
        let value = serde_json::to_value(&transport).unwrap();
        assert_eq!(value["order"], named);
        let back: contracts::VoxelTransportSummary = serde_json::from_value(value).unwrap();
        assert_eq!(back, transport);
    }
    let mut without = serde_json::to_value(&transport).unwrap();
    without.as_object_mut().unwrap().remove("order");
    assert!(serde_json::from_value::<contracts::VoxelTransportSummary>(without).is_err());
}

/// The beads study of set 10 with a gadoxetate cell section that passes `check_voxel_cells`.
fn voxel_cells_study() -> Study {
    let (mut study, _) = voxel_study("vessels_10_ged_beads.study.json");
    let field = study.fields[0].id.clone();
    let mut cells = cells_json();
    cells["species"] = serde_json::json!([{"species": "S", "field": field}]);
    cells["parameters"] = serde_json::json!([{"id": "k", "value": 2.0}]);
    cells["split_step"] = 0.5.into();
    cells["rtol"] = 1e-4.into();
    cells.as_object_mut().unwrap().remove("areas");
    study.cells = Some(serde_json::from_value(cells).unwrap());
    study
}

fn voxel_cells_err(change: impl FnOnce(&mut contracts::CellsSpec)) -> String {
    let mut study = voxel_cells_study();
    change(study.cells.as_mut().unwrap());
    contracts::check_voxel_cells(&study)
        .unwrap_err()
        .to_string()
}

#[test]
fn a_voxel_study_without_bile_needs_a_blood_link() {
    let study = voxel_cells_study();
    assert_eq!(study.time.dt, 0.25);
    contracts::check_voxel_cells(&study).unwrap();
    let (_, scene) = voxel_study("vessels_10_ged_beads.study.json");
    check_voxels(&study, &scene).unwrap();
    let none = voxel_cells_err(|c| c.species.clear());
    assert!(
        none.ends_with(
            "cells.species: the cells need a species linked to a field of the blood phase"
        ),
        "{none}"
    );
    // Links to fields of the bile phase alone do not do.
    let link = |species: &str, field: &str| serde_json::json!({"species": species, "field": field});
    let error = bile_err(|v| v["cells"]["species"] = serde_json::json!([link("S_bi", "ged_bile")]));
    assert!(
        error.ends_with(
            "cells.species: the cells need a species linked to a field of the blood phase"
        ),
        "{error}"
    );
}

/// The trees study of set 10 as JSON with two fields of the blood phase, `S` and `P` (the
/// study's `ged`, its boundaries kept), of porosity 0.15 each, and cells linking the model's
/// `S_ext` to `S` and `P_ext` to `P`.
fn two_blood_links_json() -> (serde_json::Value, Scene) {
    let (mut value, scene) = trees_study_json();
    let mut s = value["fields"][0].clone();
    s["id"] = "S".into();
    let mut p = s.clone();
    p["id"] = "P".into();
    value["fields"] = serde_json::json!([s, p]);
    let mut cells = cells_json();
    cells["species"] = serde_json::json!([
        {"species": "S_ext", "field": "S"},
        {"species": "P_ext", "field": "P"}
    ]);
    cells["parameters"] = serde_json::json!([{"id": "k", "value": 2.0}]);
    cells["split_step"] = 0.5.into();
    cells["rtol"] = 1e-4.into();
    cells.as_object_mut().unwrap().remove("areas");
    value["cells"] = cells;
    (value, scene)
}

/// `check_voxel_cells` of the study `value`, as `Study::from_value` loads it.
fn check_voxel_cells_json(value: serde_json::Value) -> Result<(), ContractError> {
    let study = Study::from_value(value, &voxels_dir().join("x.study.json"))?;
    contracts::check_voxel_cells(&study)
}

#[test]
fn cells_link_any_number_of_species_per_phase() {
    // Two species in the blood, each in a field of its own.
    let (value, scene) = two_blood_links_json();
    assert_eq!(value["fields"][0]["porosity"], 0.15);
    assert_eq!(value["fields"][1]["porosity"], 0.15);
    check_voxel_cells_json(value.clone()).unwrap();
    check_voxels_json(value.clone(), &scene).unwrap();
    // And two in the bile beside them.
    let mut bile = value;
    bile["bile"] = serde_json::json!({"k": 1.0});
    for id in ["S_bile", "P_bile"] {
        bile["fields"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": id, "diffusion": 300.0, "advection": true, "phase": "bile"
            }));
    }
    let species = bile["cells"]["species"].as_array_mut().unwrap();
    species.push(serde_json::json!({"species": "S_bi", "field": "S_bile"}));
    species.push(serde_json::json!({"species": "P_bi", "field": "P_bile"}));
    bile["cells"]["volumes"]["bile"] = "Vbi".into();
    check_voxel_cells_json(bile.clone()).unwrap();
    check_voxels_json(bile, &scene).unwrap();
}

#[test]
fn a_field_linked_twice_is_refused_naming_both_links() {
    let error = voxel_cells_err(|c| {
        let mut second = c.species[0].clone();
        second.species = "T".into();
        c.species.push(second);
    });
    assert!(
        error.ends_with(
            "cells.species[1]: field 'ged' is linked to 'S' already (cells.species[0]): a field \
             holds one species of the model"
        ),
        "{error}"
    );
}

#[test]
fn a_species_linked_twice_is_refused() {
    let (mut value, _) = two_blood_links_json();
    value["cells"]["species"][1]["species"] = "S_ext".into();
    let error = check_voxel_cells_json(value).unwrap_err().to_string();
    assert!(
        error.ends_with("cells.species[1]: species 'S_ext' is linked already (cells.species[0])"),
        "{error}"
    );
}

#[test]
fn blood_links_of_different_porosities_are_refused_naming_both_fields() {
    let (mut value, scene) = two_blood_links_json();
    value["fields"][1]["porosity"] = 0.2.into();
    let error = check_voxel_cells_json(value.clone())
        .unwrap_err()
        .to_string();
    assert!(
        error.ends_with(
            "cells.species: the cells' blood compartment is one share of the tissue, and the \
             fields of the blood phase they link give two: 'S' porosity 0.15, 'P' porosity 0.2"
        ),
        "{error}"
    );
    assert_eq!(
        check_voxels_json(value, &scene).unwrap_err().to_string(),
        error
    );
}

#[test]
fn a_bile_link_of_another_porosity_than_the_blood_links_is_accepted() {
    // The blood links' porosities must be one; a link of the bile phase lives in bile.fraction of
    // the tissue, 0.005 here against the blood's 0.15, and is not held to theirs.
    let (mut value, scene) = two_blood_links_json();
    value["bile"] = serde_json::json!({"k": 1.0});
    (value["fields"].as_array_mut().unwrap()).push(serde_json::json!({
        "id": "S_bile", "diffusion": 300.0, "advection": true, "phase": "bile"
    }));
    (value["cells"]["species"].as_array_mut().unwrap())
        .push(serde_json::json!({"species": "S_bi", "field": "S_bile"}));
    value["cells"]["volumes"]["bile"] = "Vbi".into();
    let study = Study::from_value(value.clone(), &voxels_dir().join("x.study.json")).unwrap();
    let bile = study.bile.as_ref();
    let porosities: Vec<f64> = (study.fields.iter())
        .map(|f| voxel_field(f, bile).unwrap().porosity)
        .collect();
    assert_eq!(porosities, [0.15, 0.15, 0.005]);
    check_voxel_cells_json(value.clone()).unwrap();
    check_voxels_json(value, &scene).unwrap();
}

#[test]
fn a_voxel_split_step_must_be_an_even_multiple_of_the_step() {
    let step = |s: f64| {
        let mut study = voxel_cells_study();
        study.cells.as_mut().unwrap().split_step = s;
        contracts::check_voxel_cells(&study)
    };
    assert!(step(5.0).is_ok());
    assert!(step(0.5).is_ok());
    for s in [0.25, 0.75] {
        let error = step(s).unwrap_err().to_string();
        assert!(
            error.contains(&format!(
                "cells.split_step ({s}) must be an even multiple of time.dt (0.25): the cells \
                 run between two halves of whole transport steps"
            )),
            "{error}"
        );
    }
    assert!(step(f64::NAN).is_err());
}

#[test]
fn with_cells_the_curve_step_is_a_whole_multiple_of_the_split_step() {
    // The curve step defaults to 1 s without cells and to the split step with them; one the
    // study gives must be a whole multiple of the split step, or its curve times would cut the
    // split steps.
    let mut study = voxel_cells_study();
    assert_eq!(study.curve_dt(), 0.5);
    let cells = study.cells.take();
    assert_eq!(study.curve_dt(), contracts::DEFAULT_CURVE_DT);
    study.cells = cells;
    let with = |curve_dt: f64| {
        let mut study = voxel_cells_study();
        study.voxel = Some(VoxelOptions {
            curve_dt: Some(curve_dt),
            ..VoxelOptions::default()
        });
        assert_eq!(study.curve_dt(), curve_dt);
        contracts::check_voxel_cells(&study)
    };
    for curve_dt in [0.5, 1.0, 5.0, 0.5 * 3.0] {
        assert!(with(curve_dt).is_ok(), "{curve_dt}");
    }
    for curve_dt in [0.25, 0.75, 1.2] {
        let error = with(curve_dt).unwrap_err().to_string();
        assert!(
            error.contains(&format!(
                "voxel.curve_dt ({curve_dt}) must be a whole multiple of cells.split_step \
                 (0.5): curve times in between would cut the split steps of the cells"
            )),
            "{error}"
        );
    }
    let (_, scene) = voxel_study("vessels_10_ged_beads.study.json");
    check_voxels(&voxel_cells_study(), &scene).unwrap();
}

#[test]
fn a_cells_rtol_below_1e_4_is_refused_where_the_cells_run_in_single() {
    // The study's checks take the default rtol, 1e-6, in the default precision, single: the
    // precision the cells run in is the device's (the CPU computes in double).
    let (_, scene) = voxel_study("vessels_10_ged_beads.study.json");
    let mut study = voxel_cells_study();
    study.cells.as_mut().unwrap().rtol = 1e-6;
    assert!(study.voxel.is_none());
    check_voxels(&study, &scene).unwrap();
    let error = contracts::check_cells_precision(&study, Precision::Single)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "cells.rtol (1e-6) is below 1e-4, which the cells in single precision cannot hold \
             (the default 1e-6 is one for double): set cells.rtol >= 1e-4, or run in double \
             (voxel.precision double, or the CPU, which computes in double)"
        ),
        "{error}"
    );
    contracts::check_cells_precision(&study, Precision::Double).unwrap();
    study.cells.as_mut().unwrap().rtol = contracts::SINGLE_CELLS_RTOL_MIN;
    contracts::check_cells_precision(&study, Precision::Single).unwrap();
    study.cells = None;
    contracts::check_cells_precision(&study, Precision::Single).unwrap();
}

#[test]
fn a_voxel_split_step_of_0_is_refused_naming_the_split_step() {
    // The default curve step is the split step: a split step of 0 is refused for itself, before
    // the curve times it would give.
    let (_, scene) = voxel_study("vessels_10_ged_beads.study.json");
    let mut study = voxel_cells_study();
    study.cells.as_mut().unwrap().split_step = 0.0;
    let error = check_voxels(&study, &scene).unwrap_err().to_string();
    assert!(
        error.contains("cells.split_step (0) must be an even multiple of time.dt"),
        "{error}"
    );
    assert!(!error.contains("voxel.curve_dt"), "{error}");
}

#[test]
fn the_field_of_the_cells_leaves_them_a_share_of_the_tissue() {
    // A porosity of 1 is all blood: the hepatocytes' share `1 - porosity` would be 0.
    let mut study = voxel_cells_study();
    contracts::check_voxel_cells(&study).unwrap();
    study.fields[0].porosity = Coefficient::Constant(1.0);
    let error = contracts::check_voxel_cells(&study)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "field 'ged': porosity 1 leaves the cells no share of the tissue (1 - porosity): \
             the field the cells take up (cells.species[0].field) needs a porosity below 1"
        ),
        "{error}"
    );
    // A field the cells do not take up may be all blood.
    let mut other = study.fields[0].clone();
    other.id = "other".into();
    study.fields[0].porosity = Coefficient::Constant(0.15);
    study.fields.push(other);
    contracts::check_voxel_cells(&study).unwrap();
}

#[test]
fn voxel_cells_take_no_areas() {
    let error = voxel_cells_err(|c| c.areas = Some(vec!["a".into()]));
    assert!(
        error.contains(
            "cells.areas: a voxel grid has no area tags, every tissue voxel holds a cell"
        ),
        "{error}"
    );
}

/// `check_voxels` of the beads study of [`voxel_cells_study`] after `change`: the error.
fn voxel_cells_scene_err(change: impl FnOnce(&mut contracts::CellsSpec)) -> String {
    let mut study = voxel_cells_study();
    let (_, scene) = voxel_study("vessels_10_ged_beads.study.json");
    check_voxels(&study, &scene).unwrap();
    change(study.cells.as_mut().unwrap());
    check_voxels(&study, &scene).unwrap_err().to_string()
}

#[test]
fn a_parameter_table_on_a_voxels_scene_is_refused() {
    // A voxels scene has no map: a table, and a replace over any map, are refused, naming the
    // parameter.
    let table = Coefficient::Table(Table {
        map: "m".into(),
        points: vec![[0.0, 0.0], [1.0, 1.0]],
    });
    let error = voxel_cells_scene_err(|c| {
        c.parameters.push(contracts::CellParameter {
            id: "p".into(),
            value: table.clone(),
            replace: None,
        })
    });
    assert!(
        error.contains("cells.parameters[1] 'p': the voxel engine takes a number"),
        "{error}"
    );
    let error = voxel_cells_scene_err(|c| {
        c.parameters[0].replace = Some(contracts::Replace {
            map: "m".into(),
            above: 0.5,
            value: Coefficient::Constant(1.0),
        })
    });
    assert!(
        error.contains("cells.parameters[0] 'k': the voxel engine takes a number"),
        "{error}"
    );
}

#[test]
fn a_voxel_cell_species_names_a_field_of_the_study() {
    let error = voxel_cells_err(|c| c.species[0].field = "nope".into());
    assert!(
        error.contains(
            "cells.species[0].field 'nope': the study has no field 'nope', its fields are [ged]"
        ),
        "{error}"
    );
}

/// The beads study of set 10 (a grid of 250 x 250 x 50 voxels of 400 um, 3 levels) with the
/// `voxel` section `voxel`, as JSON.
fn observation_study_json(voxel: serde_json::Value) -> (serde_json::Value, Scene) {
    let (study, scene) = voxel_study("vessels_10_ged_beads.study.json");
    let mut value = serde_json::to_value(&study).unwrap();
    value["voxel"] = voxel;
    (value, scene)
}

/// The error of `check_voxels` for the beads study with the `voxel` section `voxel`.
fn observation_err(voxel: serde_json::Value) -> String {
    let (value, scene) = observation_study_json(voxel);
    check_voxels_json(value, &scene).unwrap_err().to_string()
}

/// The same for the beads study with the cells of `voxel_cells_study` (its field 'ged' coupled).
fn observation_cells_err(voxel: serde_json::Value) -> String {
    let mut value = serde_json::to_value(voxel_cells_study()).unwrap();
    value["voxel"] = voxel;
    let (_, scene) = voxel_study("vessels_10_ged_beads.study.json");
    check_voxels_json(value, &scene).unwrap_err().to_string()
}

fn box_region(id: &str, min: [f64; 3], max: [f64; 3]) -> serde_json::Value {
    serde_json::json!({"id": id, "min_um": min, "max_um": max})
}

#[test]
fn a_region_id_must_be_a_plain_name_given_once() {
    let plain = "the id must be non-empty, not 'all' (the whole grid) and hold neither '/' nor '.'";
    for id in ["", "all", "a/b", "a.b"] {
        let error =
            observation_err(serde_json::json!({"regions": [box_region(id, [0.0; 3], [800.0; 3])]}));
        assert!(
            error.contains(&format!("voxel.regions[0] '{id}': {plain}")),
            "{id}: {error}"
        );
    }
    let ok = box_region("a", [0.0; 3], [800.0; 3]);
    let error = observation_err(serde_json::json!({"regions": [ok.clone(), ok]}));
    assert!(
        error.contains("voxel.regions[1] 'a': a second region of the same id"),
        "{error}"
    );
}

/// At most `REGIONS_LIMIT` regions: their boxes are constants of the observation's program on a
/// CUDA device, which NVRTC refuses past 64 KiB. A study at the limit loads; one more is refused
/// naming the key, the limit and the count.
#[test]
fn a_study_holds_at_most_the_limit_of_regions() {
    let regions = |count: usize| -> Vec<serde_json::Value> {
        (0..count)
            .map(|i| box_region(&format!("r{i}"), [0.0; 3], [800.0; 3]))
            .collect()
    };
    let (value, scene) =
        observation_study_json(serde_json::json!({"regions": regions(contracts::REGIONS_LIMIT)}));
    check_voxels_json(value, &scene).unwrap();
    let error =
        observation_err(serde_json::json!({"regions": regions(contracts::REGIONS_LIMIT + 1)}));
    assert!(
        error.contains("voxel.regions: at most 1000 regions, got 1001"),
        "{error}"
    );
}

/// Two agents of one protocol for the same field would add their terms silently: refused, in
/// MRI and in CT, naming the second agent and its field; one agent per protocol and field loads.
#[test]
fn a_second_agent_of_the_same_field_is_refused() {
    let error = observation_err(serde_json::json!({
        "mri": {"field_t": 3.0, "agents": [{"field": "ged"}, {"field": "ged"}]}
    }));
    assert!(
        error.contains("voxel.mri.agents[1] (field 'ged'): a second agent of the same field"),
        "{error}"
    );
    let error = observation_err(serde_json::json!({
        "ct": {"hu0": 40, "agents": [{"field": "ged", "k": [1, 1, 1]}, {"field": "ged", "k": [2, 2, 2]}]}
    }));
    assert!(
        error.contains("voxel.ct.agents[1] (field 'ged'): a second agent of the same field"),
        "{error}"
    );
    let (value, scene) = observation_study_json(serde_json::json!({
        "mri": {"field_t": 3.0, "agents": [{"field": "ged"}]},
        "ct": {"hu0": 40, "agents": [{"field": "ged", "k": [1, 1, 1]}]}
    }));
    check_voxels_json(value, &scene).unwrap();
}

#[test]
fn a_region_box_needs_min_below_max_on_every_axis() {
    let error = observation_err(
        serde_json::json!({"regions": [box_region("a", [0.0, 800.0, 0.0], [800.0, 800.0, 800.0])]}),
    );
    assert!(error.contains("voxel.regions[0]"), "{error}");
    assert!(
        error.contains("min_um") && error.contains("on y"),
        "{error}"
    );
}

#[test]
fn a_region_box_holding_no_voxel_centre_is_refused() {
    // Voxel centres lie at 200, 600, ...: [210, 590) holds none on x; [0, 100000) all.
    let error = observation_err(
        serde_json::json!({"regions": [box_region("a", [210.0, 0.0, 0.0], [590.0, 800.0, 800.0])]}),
    );
    assert!(error.contains("voxel.regions[0]"), "{error}");
    assert!(
        error.contains("no voxel centre") && error.contains("on x"),
        "{error}"
    );
    // A box past the grid holds none either.
    let error = observation_err(
        serde_json::json!({"regions": [box_region("a", [0.0, 0.0, 30000.0], [800.0, 800.0, 40000.0])]}),
    );
    assert!(
        error.contains("no voxel centre") && error.contains("on z"),
        "{error}"
    );
    // The upper bound is open: [0, 200) holds no centre, [0, 200.5) the first.
    let error = observation_err(
        serde_json::json!({"regions": [box_region("a", [0.0; 3], [200.0, 800.0, 800.0])]}),
    );
    assert!(error.contains("no voxel centre"), "{error}");
    let (value, scene) = observation_study_json(serde_json::json!({
        "regions": [box_region("a", [0.0; 3], [200.5, 800.0, 800.0])]
    }));
    check_voxels_json(value, &scene).unwrap();
}

#[test]
fn an_agent_names_a_field_of_the_study() {
    let error = observation_err(
        serde_json::json!({"mri": {"field_t": 3.0, "agents": [{"field": "nope"}]}}),
    );
    assert!(
        error.contains("voxel.mri.agents[0]") && error.contains("'nope'"),
        "{error}"
    );
    assert!(error.contains("[ged]"), "{error}");
    let error = observation_err(
        serde_json::json!({"ct": {"hu0": 40, "agents": [{"field": "nope", "k": [1, 1, 1]}]}}),
    );
    assert!(
        error.contains("voxel.ct.agents[0]") && error.contains("'nope'"),
        "{error}"
    );
}

#[test]
fn cell_species_is_refused_without_cells_and_required_for_the_coupled_field() {
    let error = observation_err(serde_json::json!({
        "mri": {"field_t": 3.0, "agents": [{"field": "ged", "cell_species": "S"}]}
    }));
    assert!(
        error.contains("voxel.mri.agents[0]") && error.contains("cell_species"),
        "{error}"
    );
    assert!(error.contains("no cells"), "{error}");
    let error = observation_err(serde_json::json!({
        "ct": {"hu0": 40, "agents": [{"field": "ged", "cell_species": "S", "k": [1, 1, 1]}]}
    }));
    assert!(
        error.contains("voxel.ct.agents[0]") && error.contains("no cells"),
        "{error}"
    );
    // With cells the coupled field needs its species, in MRI and CT alike.
    let error = observation_cells_err(serde_json::json!({
        "mri": {"field_t": 3.0, "agents": [{"field": "ged"}]}
    }));
    assert!(
        error.contains("voxel.mri.agents[0]") && error.contains("cell_species"),
        "{error}"
    );
    let error = observation_cells_err(serde_json::json!({
        "ct": {"hu0": 40, "agents": [{"field": "ged", "k": [1, 1, 1]}]}
    }));
    assert!(
        error.contains("voxel.ct.agents[0]") && error.contains("cell_species"),
        "{error}"
    );
    // With it both load.
    let mut value = serde_json::to_value(voxel_cells_study()).unwrap();
    value["voxel"] = serde_json::json!({
        "mri": {"field_t": 3.0, "agents": [{"field": "ged", "cell_species": "S"}]}
    });
    let (_, scene) = voxel_study("vessels_10_ged_beads.study.json");
    check_voxels_json(value, &scene).unwrap();
}

/// `cell_species` belongs to the agent of the field the cells take up alone: the cells' amount
/// is that field's, so on another field's agent it would count the cells' species twice, at the
/// other field's porosity.
#[test]
fn cell_species_is_refused_on_an_agent_of_another_field() {
    let mut value = serde_json::to_value(voxel_cells_study()).unwrap();
    let mut other = value["fields"][0].clone();
    other["id"] = "other".into();
    value["fields"].as_array_mut().unwrap().push(other);
    let (_, scene) = voxel_study("vessels_10_ged_beads.study.json");
    for (key, protocol) in [
        (
            "mri",
            serde_json::json!({"field_t": 3.0, "agents": [
                {"field": "ged", "cell_species": "S"},
                {"field": "other", "cell_species": "S"},
            ]}),
        ),
        (
            "ct",
            serde_json::json!({"hu0": 40, "agents": [
                {"field": "ged", "cell_species": "S", "k": [1, 1, 1]},
                {"field": "other", "cell_species": "S", "k": [1, 1, 1]},
            ]}),
        ),
    ] {
        let mut study = value.clone();
        study["voxel"] = serde_json::json!({ key: protocol });
        let error = check_voxels_json(study.clone(), &scene)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(&format!("voxel.{key}.agents[1] (field 'other')"))
                && error.contains("cell_species")
                && error.contains("cells.species[0].field 'ged'"),
            "{error}"
        );
        // Without it on the other field's agent the study loads.
        let agents = study["voxel"][key]["agents"].as_array_mut().unwrap();
        agents[1].as_object_mut().unwrap().remove("cell_species");
        check_voxels_json(study, &scene).unwrap();
    }
}

/// With several links to fields of the blood phase, the agent of each linked field names the
/// species whose amount in the cells is its concentration there.
#[test]
fn cell_species_is_required_on_the_agent_of_every_linked_blood_field() {
    let (value, scene) = two_blood_links_json();
    let with = |agents: serde_json::Value| {
        let mut study = value.clone();
        study["voxel"] = serde_json::json!({"mri": {"field_t": 3.0, "agents": agents}});
        check_voxels_json(study, &scene)
    };
    with(serde_json::json!([
        {"field": "S", "cell_species": "S_ext"},
        {"field": "P", "cell_species": "P_ext"},
    ]))
    .unwrap();
    let error = with(serde_json::json!([
        {"field": "S", "cell_species": "S_ext"},
        {"field": "P"},
    ]))
    .unwrap_err()
    .to_string();
    assert!(
        error.ends_with(
            "voxel.mri.agents[1] (field 'P'): the field is one the cells take up \
             (cells.species[1].field): cell_species names the species whose amount in the cells \
             is its concentration there"
        ),
        "{error}"
    );
}

#[test]
fn the_mri_field_strength_is_required_without_a_blood_r1_and_tabulated() {
    let error = observation_err(serde_json::json!({"mri": {"agents": [{"field": "ged"}]}}));
    assert!(
        error.contains("voxel.mri.field_t") && error.contains("r1.blood"),
        "{error}"
    );
    // r1.blood alone does without a field strength.
    let (value, scene) = observation_study_json(serde_json::json!({
        "mri": {"agents": [{"field": "ged", "r1": {"blood": 7.0}}]}
    }));
    check_voxels_json(value, &scene).unwrap();
    let error = observation_err(serde_json::json!({"mri": {"field_t": 2.0}}));
    assert!(error.contains("voxel.mri.field_t 2"), "{error}");
    for (t, _) in contracts::ZIEMIAN_2021_BLOOD_R1 {
        assert!(error.contains(&t.to_string()), "{t}: {error}");
    }
}

#[test]
fn the_mri_level_is_one_of_the_grids() {
    let (value, scene) = observation_study_json(serde_json::json!({"mri": {"level": 2}}));
    check_voxels_json(value, &scene).unwrap();
    let error = observation_err(serde_json::json!({"mri": {"level": 3}}));
    assert!(
        error.contains("voxel.mri.level 3") && error.contains("coarsest level 2"),
        "{error}"
    );
}

#[test]
fn the_mri_sequence_numbers_are_finite_positive_and_the_flip_angle_is_below_180() {
    for key in ["tr_s", "te_s", "t1_s", "t2s_s", "m0"] {
        for bad in [0.0, -1.0] {
            let error = observation_err(serde_json::json!({"mri": {key: bad}}));
            assert!(
                error.contains(&format!("voxel.mri.{key}")),
                "{key} {bad}: {error}"
            );
        }
    }
    for bad in [0.0, 180.0, -5.0, 200.0] {
        let error = observation_err(serde_json::json!({"mri": {"flip_deg": bad}}));
        assert!(error.contains("voxel.mri.flip_deg"), "{bad}: {error}");
    }
}

#[test]
fn a_field_named_like_a_result_array_is_refused() {
    // A `cells.*` name no field takes: ids hold no '.' at load.
    for name in ["mri", "ct"] {
        let (study, scene) = voxel_study("vessels_10_ged_beads.study.json");
        let mut value = serde_json::to_value(&study).unwrap();
        value["fields"][0]["id"] = name.into();
        let error = check_voxels_json(value, &scene).unwrap_err().to_string();
        assert!(
            error.contains(&format!("field '{name}'")),
            "{name}: {error}"
        );
    }
}

#[test]
fn the_mri_defaults_are_the_gadoxetate_models() {
    let mri: MriProtocol = serde_json::from_str(r#"{"field_t": 3.0}"#).unwrap();
    assert_eq!(mri.level, 0);
    assert_eq!(mri.tr_s, 0.1);
    assert_eq!(mri.te_s, 0.005);
    assert_eq!(mri.flip_deg, 80.0);
    assert_eq!(mri.m0, 1.0);
    assert_eq!(mri.t1_s, 0.55);
    assert_eq!(mri.t2s_s, 0.045);
    assert_eq!(
        mri,
        MriProtocol {
            field_t: Some(3.0),
            ..MriProtocol::default()
        }
    );
    assert_eq!(mri.blood_r1(), Some(6.4));
    assert_eq!(MriProtocol::default().blood_r1(), None);
    let off = MriProtocol {
        field_t: Some(2.0),
        ..MriProtocol::default()
    };
    assert_eq!(off.blood_r1(), None);
    let agent: contracts::MriAgent = serde_json::from_str(r#"{"field": "ged"}"#).unwrap();
    assert_eq!(agent.r1, contracts::Shares::default());
    assert_eq!(agent.r2s, contracts::Shares::default());
    assert_eq!(contracts::GADOXETATE_R1_CELLS, 14.6);
    for (t, r1) in contracts::ZIEMIAN_2021_BLOOD_R1 {
        let mri = MriProtocol {
            field_t: Some(t),
            ..MriProtocol::default()
        };
        assert_eq!(mri.blood_r1(), Some(r1));
    }
    // A protocol with the defaults loads.
    let (value, scene) = observation_study_json(serde_json::json!({
        "regions": [box_region("lobe", [0.0; 3], [8000.0; 3])],
        "mri": {"field_t": 3.0, "agents": [{"field": "ged"}]},
        "ct": {"hu0": 40, "agents": [{"field": "ged", "k": [1, 1, 1]}]}
    }));
    check_voxels_json(value, &scene).unwrap();
}

#[test]
fn the_bile_r1_defaults_to_gadoxetates_measured_in_bile() {
    // Ziemian et al. 2021, Table 2, rat bile at 37 C: 5.6 at 1.5 T and at 3 T, not the blood's
    // 8.1 and 6.4.
    let at = |t: f64| MriProtocol {
        field_t: Some(t),
        ..MriProtocol::default()
    };
    assert_eq!(at(1.5).bile_r1(), Some(5.6));
    assert_eq!(at(3.0).bile_r1(), Some(5.6));
    assert_eq!(at(1.41).bile_r1(), Some(5.6));
    assert_eq!(at(7.0).bile_r1(), Some(4.3));
    // Not measured at 4.7 T, and no strength without `field_t` or off the table.
    assert_eq!(at(4.7).bile_r1(), None);
    assert_eq!(at(2.0).bile_r1(), None);
    assert_eq!(MriProtocol::default().bile_r1(), None);
    for (t, r1) in contracts::ZIEMIAN_2021_BILE_R1 {
        assert_eq!(at(t).bile_r1(), Some(r1));
        // Every strength of the bile's table is one the protocol takes.
        assert!(
            contracts::ZIEMIAN_2021_BLOOD_R1
                .iter()
                .any(|&(f, _)| f == t)
        );
    }
}

// The bile phase.

/// The trees study of set 10 as JSON with a bile section of `k` 1 and the defaults, a bile field
/// `ged_bile` and cells linking `S` to the blood field `ged` and `S_bi` to `ged_bile`, the
/// model's bile compartment `Vbi`: a study `check_voxels` accepts.
fn bile_study_json() -> (serde_json::Value, Scene) {
    let (mut value, scene) = trees_study_json();
    value["bile"] = serde_json::json!({"k": 1.0});
    value["fields"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "id": "ged_bile", "diffusion": 300.0, "advection": true, "phase": "bile"
        }));
    let mut cells = cells_json();
    cells["species"] = serde_json::json!([
        {"species": "S", "field": "ged"},
        {"species": "S_bi", "field": "ged_bile"}
    ]);
    cells["volumes"] = serde_json::json!({"blood": "Vb", "cells": "Vc", "bile": "Vbi"});
    cells["parameters"] = serde_json::json!([{"id": "k", "value": 2.0}]);
    cells["split_step"] = 0.5.into();
    cells["rtol"] = 1e-4.into();
    cells.as_object_mut().unwrap().remove("areas");
    value["cells"] = cells;
    (value, scene)
}

/// The error of `check_voxels` for the bile study after `change`.
fn bile_err(change: impl FnOnce(&mut serde_json::Value)) -> String {
    let (mut value, scene) = bile_study_json();
    change(&mut value);
    check_voxels_json(value, &scene).unwrap_err().to_string()
}

/// The bile study, loaded.
fn bile_study() -> (Study, Scene) {
    let (value, scene) = bile_study_json();
    let study = Study::from_value(value, &voxels_dir().join("x.study.json")).unwrap();
    (study, scene)
}

#[test]
fn a_bile_study_with_two_cell_links_and_a_bile_field_passes_the_checks() {
    let (study, scene) = bile_study();
    check_voxels(&study, &scene).unwrap();
    let field = &study.fields[1];
    assert_eq!(field.phase, Phase::Bile);
    assert_eq!(study.fields[0].phase, Phase::Blood);
    let cells = study.cells.as_ref().unwrap();
    assert_eq!(cells.volumes.bile.as_deref(), Some("Vbi"));
    // A field of the blood phase and a study without bile leave the keys out.
    let value = serde_json::to_value(&study).unwrap();
    assert_eq!(value["fields"][1]["phase"], "bile");
    assert!(value["fields"][0].get("phase").is_none(), "{value}");
    let (plain, _) = trees_study_json();
    assert!(plain.get("bile").is_none(), "{plain}");
}

#[test]
fn the_bile_defaults_are_the_specs() {
    let (study, _) = bile_study();
    let bile = study.bile.as_ref().unwrap();
    assert_eq!(bile.fraction, 0.005);
    assert_eq!(bile.secretion_per_s, 4.8e-6);
    assert_eq!(bile.viscosity, 0.001);
    assert_eq!(bile.k, 1.0);
    assert_eq!(bile.root_pressure_pa, 400.0);
    assert_eq!(bile.terminal_ball_um, None);
    assert_eq!(bile.terminal_conductance_total_um3_per_s_pa, None);
}

#[test]
fn the_bile_k_defaults_to_the_calibrated_value() {
    // The value of set 10 at 100 um for a highest bile pressure of 2 kPa with the root at 400 Pa
    // (docs/methods/voxel/perfusion.md, the calibration of the bile's permeability).
    assert_eq!(contracts::BILE_K_UM2, 0.0609);
    let (mut value, _) = bile_study_json();
    value["bile"] = serde_json::json!({});
    let study = Study::from_value(value, &voxels_dir().join("x.study.json")).unwrap();
    assert_eq!(study.bile.as_ref().unwrap().k, contracts::BILE_K_UM2);
    // A study's own value stays its own.
    let (study, _) = bile_study();
    assert_eq!(study.bile.unwrap().k, 1.0);
}

#[test]
fn the_shipped_bile_study_is_checked() {
    // The trees study of set 10 with the bile phase at its defaults: the blood field of the cell
    // study, the bile field beside it, the variant model linked to both, the MRI of the agent in
    // both phases, 1800 s with an output every 10 s, single precision.
    let (study, scene) = voxel_study("vessels_10_ged_trees_bile.study.json");
    check_voxels(&study, &scene).unwrap();
    let (cells_study, _) = voxel_study("vessels_10_ged_trees_cells.study.json");
    assert_eq!(study.scene, cells_study.scene);
    assert_eq!(voxel_spec_of(&scene).voxel_um, 400.0);
    let bile = study.bile.as_ref().unwrap();
    let defaults: Bile = serde_json::from_value(serde_json::json!({})).unwrap();
    assert_eq!(bile, &defaults);
    assert_eq!(bile.k, contracts::BILE_K_UM2);
    assert_eq!(study.perfusion, cells_study.perfusion);
    assert_eq!(study.fields[0], cells_study.fields[0]);
    let field = &study.fields[1];
    assert_eq!((field.id.as_str(), field.phase), ("ged_bile", Phase::Bile));
    assert_eq!(field.diffusion, Coefficient::Constant(300.0));
    assert!(field.advection && field.boundaries.is_empty());

    let cells = study.cells.as_ref().unwrap();
    assert!(cells.model.ends_with("gdeobdtpa_liver_bile.xml"));
    let links: Vec<(&str, &str)> = (cells.species.iter())
        .map(|l| (l.species.as_str(), l.field.as_str()))
        .collect();
    assert_eq!(links, [("ged_ext", "ged"), ("ged_bi", "ged_bile")]);
    assert_eq!(cells.volumes.bile.as_deref(), Some("Vbi"));

    let voxel = study.voxel.as_ref().unwrap();
    assert_eq!(voxel.precision, Precision::Single);
    let agents: Vec<(&str, Option<&str>)> = (voxel.mri.as_ref().unwrap().agents.iter())
        .map(|a| (a.field.as_str(), a.cell_species.as_deref()))
        .collect();
    assert_eq!(agents, [("ged", Some("ged")), ("ged_bile", None)]);

    assert_eq!(study.time.end, 1800.0);
    let every_10_s: Vec<f64> = (0..=180).map(|i| f64::from(i) * 10.0).collect();
    assert_eq!(study.time.outputs, every_10_s);
    // Every 10 s four images from level 1; every image from level 0 every 600 s.
    let images = serde_json::to_value(&voxel.images).unwrap();
    assert_eq!(
        images,
        serde_json::json!([
            {"images": ["ged", "ged_bile", "cells.ged", "mri"], "level": 1},
            {"times": [0.0, 600.0, 1200.0, 1800.0], "level": 0}
        ])
    );
}

#[test]
fn bile_needs_the_trees() {
    let (mut value, scene) = observation_study_json(serde_json::json!({}));
    value["bile"] = serde_json::json!({"k": 1.0});
    let error = check_voxels_json(value, &scene).unwrap_err().to_string();
    assert_eq!(
        error,
        "bile: the bile phase drains through the biliary tree, which \
         mesh.terminals 'beads' does not simulate: use 'trees'"
    );
}

#[test]
fn the_bile_numbers_are_checked_by_name() {
    let (study, scene) = bile_study();
    let error = |change: &dyn Fn(&mut Bile)| {
        let mut study = study.clone();
        change(study.bile.as_mut().unwrap());
        check_voxels(&study, &scene).unwrap_err().to_string()
    };
    for f in [0.0, 1.0, -0.1, f64::NAN] {
        assert!(
            error(&|b| b.fraction = f)
                .ends_with(&format!("bile.fraction must be in (0, 1), got {f}")),
            "{f}"
        );
    }
    type Set = fn(&mut Bile, f64);
    let positive: [(&str, Set); 4] = [
        ("secretion_per_s", |b, v| b.secretion_per_s = v),
        ("viscosity", |b, v| b.viscosity = v),
        ("k", |b, v| b.k = v),
        ("terminal_conductance_total_um3_per_s_pa", |b, v| {
            b.terminal_conductance_total_um3_per_s_pa = Some(v)
        }),
    ];
    for (key, set) in positive {
        for v in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            let e = error(&|b| set(b, v));
            assert!(
                e.ends_with(&format!("bile.{key} must be finite and > 0, got {v}")),
                "{key} {v}: {e}"
            );
        }
    }
    for p in [f64::INFINITY, f64::NAN] {
        let e = error(&|b| b.root_pressure_pa = p);
        assert!(
            e.ends_with(&format!("bile.root_pressure_pa must be finite, got {p}")),
            "{e}"
        );
    }
    // The root pressure may be 0 or below (relative to the venous root's).
    let mut below = study.clone();
    below.bile.as_mut().unwrap().root_pressure_pa = -10.0;
    check_voxels(&below, &scene).unwrap();
    // The schema states the bounds the checks enforce, so an editor shows them.
    let schema: serde_json::Value =
        serde_json::from_str(include_str!("../../../schemas/study-1.schema.json")).unwrap();
    let bile = &schema["$defs"]["Bile"]["properties"];
    assert_eq!(bile["fraction"]["exclusiveMinimum"], 0);
    assert_eq!(bile["fraction"]["exclusiveMaximum"], 1);
    for (key, _) in positive {
        assert_eq!(bile[key]["exclusiveMinimum"], 0, "{key}: {}", bile[key]);
    }
}

#[test]
fn the_bile_terminal_ball_spans_at_least_a_voxel() {
    let (study, scene) = bile_study();
    assert_eq!(voxel_spec_of(&scene).voxel_um, 400.0);
    for r in [100.0, 0.0, f64::NAN] {
        let mut small = study.clone();
        small.bile.as_mut().unwrap().terminal_ball_um = Some(r);
        let error = check_voxels(&small, &scene).unwrap_err().to_string();
        assert!(
            error.ends_with(&format!(
                "bile.terminal_ball_um ({r}) is below the voxel (400 um)"
            )),
            "{error}"
        );
    }
    let mut voxel = study.clone();
    voxel.bile.as_mut().unwrap().terminal_ball_um = Some(400.0);
    check_voxels(&voxel, &scene).unwrap();
}

#[test]
fn bile_fraction_and_porosity_leave_the_hepatocytes_a_share() {
    let error = bile_err(|v| v["bile"]["fraction"] = 0.85.into());
    assert!(
        error.ends_with(
            "field 'ged': porosity 0.15 and bile.fraction 0.85 leave the hepatocytes no share \
             of the tissue: porosity + fraction must be below 1"
        ),
        "{error}"
    );
    let (mut value, scene) = bile_study_json();
    value["bile"]["fraction"] = 0.849.into();
    check_voxels_json(value, &scene).unwrap();
    // Every field of the blood phase, the cells' or not.
    let error = bile_err(|v| {
        let mut other = v["fields"][0].clone();
        other["id"] = "other".into();
        other["porosity"] = 1.0.into();
        v["fields"].as_array_mut().unwrap().push(other);
    });
    assert!(
        error.ends_with(
            "field 'other': porosity 1 and bile.fraction 0.005 leave the hepatocytes no share \
             of the tissue: porosity + fraction must be below 1"
        ),
        "{error}"
    );
}

#[test]
fn a_bile_field_needs_the_bile_section() {
    let error = bile_err(|v| {
        v.as_object_mut().unwrap().remove("bile");
        v.as_object_mut().unwrap().remove("cells");
    });
    assert!(
        error.ends_with("field 'ged_bile': phase 'bile' needs the study's bile section"),
        "{error}"
    );
}

#[test]
fn a_bile_field_has_no_inflow() {
    for tag in ["B_root", "A_root"] {
        let error = bile_err(|v| {
            v["fields"][1]["boundaries"] = serde_json::json!([{"tag": tag, "dirichlet": 0.5}]);
        });
        assert!(
            error.ends_with(&format!(
                "field 'ged_bile': a field of the bile phase has no inflow, its one boundary is \
                 the outflow at B_root: remove boundary '{tag}'"
            )),
            "{error}"
        );
    }
    // Nor an inflow table.
    let error = bile_err(|v| {
        v["voxel"] = serde_json::json!({"inflow": [
            {"tag": "A_root", "field": "ged_bile", "points": [[0.0, 1.0]]}
        ]});
    });
    assert!(
        error.ends_with(
            "voxel.inflow[0] (tag 'A_root', field 'ged_bile'): a field of the bile phase has no \
             inflow, its one boundary is the outflow at B_root"
        ),
        "{error}"
    );
}

#[test]
fn a_bile_field_takes_its_porosity_from_the_bile_fraction() {
    let error = bile_err(|v| v["fields"][1]["porosity"] = 0.005.into());
    assert!(
        error.ends_with(
            "field 'ged_bile': a field of the bile phase lives in bile.fraction of the tissue: \
             leave out its porosity"
        ),
        "{error}"
    );
}

#[test]
fn voxel_field_of_a_bile_field_takes_the_bile_fraction() {
    let (study, _) = bile_study();
    let bile = study.bile.as_ref();
    let field = voxel_field(&study.fields[1], bile).unwrap();
    assert_eq!(field.porosity, 0.005);
    assert_eq!(field.phase, Phase::Bile);
    assert_eq!(field.diffusion, 300.0);
    let blood = voxel_field(&study.fields[0], bile).unwrap();
    assert_eq!((blood.porosity, blood.phase), (0.15, Phase::Blood));
    let error = voxel_field(&study.fields[1], None).unwrap_err().to_string();
    assert!(
        error.ends_with("field 'ged_bile': phase 'bile' needs the study's bile section"),
        "{error}"
    );
}

#[test]
fn a_bile_link_needs_the_bile_volume() {
    let error = bile_err(|v| {
        v["cells"]["volumes"]
            .as_object_mut()
            .unwrap()
            .remove("bile");
    });
    assert!(
        error.ends_with(
            "cells.species[1] 'S_bi': the species of the bile field 'ged_bile' lives in \
             cells.volumes.bile, which the study does not give"
        ),
        "{error}"
    );
    // The bile's volume without the bile section.
    let mut study = voxel_cells_study();
    study.cells.as_mut().unwrap().volumes.bile = Some("Vbi".into());
    let error = contracts::check_voxel_cells(&study)
        .unwrap_err()
        .to_string();
    assert!(
        error.ends_with(
            "cells.volumes.bile: the bile's volume is bile.fraction of the tissue, and the study \
             has no bile section"
        ),
        "{error}"
    );
    // The bile's volume without a bile link: the model's bile compartment, no species of it
    // coupled.
    let (mut value, scene) = bile_study_json();
    value["cells"]["species"].as_array_mut().unwrap().pop();
    check_voxels_json(value, &scene).unwrap();
}

#[test]
fn a_bile_agent_has_no_cell_species() {
    let agent_err = |protocol: &str, agent: serde_json::Value| {
        bile_err(|v| {
            v["voxel"] = match protocol {
                "mri" => serde_json::json!({"mri": {"field_t": 3.0, "agents": [agent]}}),
                _ => serde_json::json!({"ct": {"hu0": 40, "agents": [agent]}}),
            };
        })
    };
    let at = |protocol: &str, key: &str| {
        format!(
            "voxel.{protocol}.agents[0] (field 'ged_bile', phase bile): {key} is for a field of \
             the blood phase"
        )
    };
    for (key, agent) in [
        (
            "cell_species",
            serde_json::json!({"field": "ged_bile", "cell_species": "S_bi"}),
        ),
        (
            "r1.blood",
            serde_json::json!({"field": "ged_bile", "r1": {"blood": 6.0}}),
        ),
        (
            "r1.cells",
            serde_json::json!({"field": "ged_bile", "r1": {"cells": 14.6}}),
        ),
        (
            "r2s.blood",
            serde_json::json!({"field": "ged_bile", "r2s": {"blood": 1.0}}),
        ),
        (
            "r2s.cells",
            serde_json::json!({"field": "ged_bile", "r2s": {"cells": 1.0}}),
        ),
    ] {
        let error = agent_err("mri", agent);
        assert!(error.ends_with(&at("mri", key)), "{key}: {error}");
    }
    let error = agent_err(
        "ct",
        serde_json::json!({"field": "ged_bile", "cell_species": "S_bi", "k": [1, 1, 1]}),
    );
    assert!(error.ends_with(&at("ct", "cell_species")), "{error}");
    let error = agent_err(
        "ct",
        serde_json::json!({"field": "ged_bile", "k": [1, 1, 1]}),
    );
    assert!(error.ends_with(&at("ct", "k")), "{error}");
    // A blood field's agent takes no share in bile.
    for (key, agent) in [
        (
            "r1.bile",
            serde_json::json!({"field": "ged", "cell_species": "S", "r1": {"bile": 6.0}}),
        ),
        (
            "r2s.bile",
            serde_json::json!({"field": "ged", "cell_species": "S", "r2s": {"bile": 1.0}}),
        ),
    ] {
        let error = agent_err("mri", agent);
        assert!(
            error.ends_with(&format!(
                "voxel.mri.agents[0] (field 'ged', phase blood): {key} is for a field of the \
                 bile phase"
            )),
            "{key}: {error}"
        );
    }
    // The bile field's agent takes its bile and lumen shares; without r1.bile it needs a field
    // strength at which gadoxetate's r1 in bile is measured, its default.
    let (mut value, scene) = bile_study_json();
    value["voxel"] = serde_json::json!({"mri": {"field_t": 3.0, "agents": [
        {"field": "ged", "cell_species": "S"},
        {"field": "ged_bile", "r1": {"bile": 6.0, "lumen": 6.0}, "r2s": {"bile": 1.0}}
    ]}});
    check_voxels_json(value, &scene).unwrap();
    let error = bile_err(|v| {
        v["voxel"] = serde_json::json!({"mri": {"agents": [{"field": "ged_bile"}]}});
    });
    assert!(
        error.contains("voxel.mri.field_t is absent while voxel.mri.agents[0].r1.bile is"),
        "{error}"
    );
    let (mut value, scene) = bile_study_json();
    value["voxel"] = serde_json::json!({"mri": {"agents": [
        {"field": "ged_bile", "r1": {"bile": 6.0}}
    ]}});
    check_voxels_json(value, &scene).unwrap();
    // At 4.7 T the bile's r1 is not measured: the agent gives its own, which the blood's field
    // does not need.
    let error = bile_err(|v| {
        v["voxel"] = serde_json::json!({"mri": {"field_t": 4.7, "agents": [
            {"field": "ged", "cell_species": "S"},
            {"field": "ged_bile"}
        ]}});
    });
    assert!(
        error.contains("voxel.mri.agents[1].r1.bile is absent")
            && error.contains("field_t 4.7")
            && error.contains("[1.41, 1.5, 3, 7] T"),
        "{error}"
    );
    for (t, bile) in [(4.7, Some(6.0)), (7.0, None), (1.5, None)] {
        let (mut value, scene) = bile_study_json();
        let mut agent = serde_json::json!({"field": "ged_bile"});
        if let Some(bile) = bile {
            agent["r1"] = serde_json::json!({"bile": bile});
        }
        value["voxel"] = serde_json::json!({"mri": {"field_t": t, "agents": [
            {"field": "ged", "cell_species": "S"},
            agent
        ]}});
        check_voxels_json(value, &scene).unwrap();
    }
}

#[test]
fn the_finite_elements_refuse_the_bile_phase() {
    let scene = Scene::load(data("scene-lobules.json")).unwrap();
    let study = Study::load(data("study-minimal.json")).unwrap();
    check_fem(&study, &scene).unwrap();
    let mut bile = study.clone();
    bile.bile = Some(serde_json::from_value(serde_json::json!({"k": 1.0})).unwrap());
    let error = check_fem(&bile, &scene).unwrap_err().to_string();
    assert!(
        error.ends_with("bile: the finite elements have no bile phase"),
        "{error}"
    );
    let mut field = study.clone();
    field.fields[0].phase = Phase::Bile;
    let error = check_fem(&field, &scene).unwrap_err().to_string();
    assert!(
        error.ends_with("field 'oxygen': the finite elements have no bile phase"),
        "{error}"
    );
    let mut volume = cells_study(cells_json());
    check_fem(&volume, &scene).unwrap();
    volume.cells.as_mut().unwrap().volumes.bile = Some("Vbi".into());
    let error = check_fem(&volume, &scene).unwrap_err().to_string();
    assert!(
        error.ends_with("cells.volumes.bile: the finite elements have no bile phase"),
        "{error}"
    );
}

fn input_file(name: &str, stored: Option<&str>) -> contracts::InputFile {
    contracts::InputFile {
        name: name.into(),
        sha256: "0".repeat(64),
        bytes: 1234,
        stored: stored.map(String::from),
    }
}

fn sample_provenance() -> contracts::Provenance {
    use std::collections::BTreeMap;
    let trees = |v: u64| BTreeMap::from([("A".to_string(), v), ("V".to_string(), v + 1)]);
    contracts::Provenance {
        simulation: contracts::SimulationRecord {
            study: input_file("study.json", Some("inputs/study.json")),
            scene: input_file("scene.json", None),
            vessels: Some(input_file("vessels.h5", None)),
            cell_model: None,
        },
        engine: contracts::EngineRecord {
            version: "0.1.0".into(),
            commit: Some("8f0ee8b8".into()),
            dirty: Some(false),
            profile: "release".into(),
            rustc: "1.90.0".into(),
            cuda: true,
        },
        voxels: contracts::VoxelsRecord {
            min_um: [0.0; 3],
            voxel_um: 20.0,
            dims: [250, 250, 50],
            levels: vec![[250, 250, 50], [125, 125, 25]],
            voxels: 3_125_000,
        },
        composition: contracts::CompositionRecord {
            tissue_voxels: 3_000_000,
            tissue_um3: 2.4e10,
            blood_um3: 1.2e9,
            bile_um3: Some(1e8),
            lumen_um3: BTreeMap::from([("A".to_string(), 1.5e8)]),
            pieces: trees(10),
            terminals: trees(5),
            roots: trees(1),
            held_voxels: 0,
            secreting_voxels: Some(2_500_000),
        },
        settings: serde_json::json!({"threads": 4, "precision": "single"}),
        run: contracts::RunRecord {
            started_utc: "2026-12-09T10:00:00Z".into(),
            ended_utc: None,
            command: vec!["voxstrata".into(), "run".into()],
            threads: 4,
            ranks: 1,
            device_requested: contracts::DeviceChoice::Auto,
            device_used: contracts::VoxelDevice::Cuda,
            precision_requested: contracts::Precision::Single,
            precision_used: contracts::Precision::Single,
        },
        runtimes: Some(contracts::RuntimesRecord {
            phases: BTreeMap::from([("plan".to_string(), 1.5)]),
            fields: vec![contracts::FieldRuntime {
                field: "ged".into(),
                plan_s: 0.5,
                steps_s: 10.0,
                output_s: 0.25,
            }],
            host_peak_bytes: None,
            device_peak_bytes: vec![1 << 30],
        }),
        infrastructure: contracts::InfrastructureRecord {
            host: "hu-gpu".into(),
            os: "Linux".into(),
            kernel: "7.0.0".into(),
            cpu: "EPYC".into(),
            cores: 256,
            memory_bytes: 2 << 40,
            devices: vec![contracts::DeviceRecord {
                index: 0,
                name: "RTX 4090".into(),
                compute_capability: [8, 9],
                memory_bytes: 24 << 30,
                driver: "575".into(),
                cuda_runtime: Some("12.9".into()),
                nvrtc: None,
                pci_bus_id: Some("0000:41:00.0".into()),
                uuid: Some("GPU-5f3c2a10-1b2c-3d4e-5f60-718293a4b5c6".into()),
            }],
        },
    }
}

/// The record of a run rides in the root attributes of `result/5`, round trips, validates against
/// the schema and is absent from the JSON where the writer keeps none.
#[test]
fn a_result_voxel_meta_with_provenance_round_trips() {
    let mut meta = contracts::VoxelResultMeta {
        contract: contracts::RESULT_VOXEL_CONTRACT.into(),
        grid: contracts::GridMeta {
            min_um: [0.0; 3],
            voxel_um: 20.0,
            dims: [250, 250, 50],
        },
        times: vec![0.0, 60.0],
        fields: vec!["ged".into()],
        properties: vec!["pressure".into()],
        mri_level: None,
        provenance: None,
    };
    let json = serde_json::to_value(&meta).unwrap();
    assert!(json.get("provenance").is_none(), "{json}");
    let validator = jsonschema::validator_for(&contracts::schema_result_voxel()).unwrap();
    assert!(validator.is_valid(&json), "{json}");

    meta.provenance = Some(sample_provenance());
    meta.check().unwrap();
    let json = serde_json::to_value(&meta).unwrap();
    assert!(json["provenance"]["run"]["ended_utc"].is_null(), "{json}");
    assert!(validator.is_valid(&json), "{json}");
    let back: contracts::VoxelResultMeta = serde_json::from_value(json).unwrap();
    assert_eq!(back, meta);
}

/// The record of a run on a scene without a vessel set (a lobule) has no vessels input: it round
/// trips with `vessels` null and validates against the schema.
#[test]
fn a_provenance_without_vessels_round_trips() {
    let mut provenance = sample_provenance();
    provenance.simulation.vessels = None;
    let meta = contracts::VoxelResultMeta {
        contract: contracts::RESULT_VOXEL_CONTRACT.into(),
        grid: contracts::GridMeta {
            min_um: [0.0; 3],
            voxel_um: 20.0,
            dims: [250, 250, 50],
        },
        times: vec![0.0, 60.0],
        fields: vec!["ged".into()],
        properties: vec!["pressure".into()],
        mri_level: None,
        provenance: Some(provenance),
    };
    meta.check().unwrap();
    let json = serde_json::to_value(&meta).unwrap();
    assert!(
        json["provenance"]["simulation"]["vessels"].is_null(),
        "{json}"
    );
    let validator = jsonschema::validator_for(&contracts::schema_result_voxel()).unwrap();
    assert!(validator.is_valid(&json), "{json}");
    let back: contracts::VoxelResultMeta = serde_json::from_value(json).unwrap();
    assert_eq!(back, meta);
}

/// An image description with its sources round trips and validates against its schema
/// (`schemas/image-info.schema.json`); its kind is snake case; one without its derivation, of
/// an unknown kind or with an unknown key does not validate.
#[test]
fn an_image_info_round_trips_with_its_sources() {
    let info = contracts::ImageInfo {
        long_name: "Gadoxetate in the cells".into(),
        units: "mM".into(),
        kind: contracts::ImageKind::CellState,
        description: "The concentration in the hepatocytes.".into(),
        derivation: contracts::Derivation {
            method: "Mean over the cell compartment".into(),
            inputs: vec![contracts::DerivationInput {
                name: "ged".into(),
                compartment: Some("cell".into()),
                role: "numerator".into(),
            }],
            parameters: vec![
                contracts::Parameter {
                    name: "r1".into(),
                    value: 6.9,
                    units: "1/(mM*s)".into(),
                    source: Some(contracts::Source {
                        citation: "A paper".into(),
                        doi: Some("10.1000/xyz".into()),
                    }),
                },
                contracts::Parameter {
                    name: "choice".into(),
                    value: 1.0,
                    units: String::new(),
                    source: None,
                },
            ],
            level: Some(2),
        },
    };
    let json = serde_json::to_value(&info).unwrap();
    assert_eq!(json["kind"], "cell_state");
    let validator = jsonschema::validator_for(&contracts::schema_image_info()).unwrap();
    let errors: Vec<String> = validator
        .iter_errors(&json)
        .map(|e| e.to_string())
        .collect();
    assert!(errors.is_empty(), "{errors:?}");
    /// A change of a description's JSON.
    type Change = fn(&mut serde_json::Value);
    let changes: [(&str, Change); 3] = [
        ("without its derivation", |j| {
            j.as_object_mut().unwrap().remove("derivation");
        }),
        ("of an unknown kind", |j| j["kind"] = "picture".into()),
        ("with an unknown key", |j| {
            j["derivation"]["extra"] = 1.into()
        }),
    ];
    for (what, change) in changes {
        let mut changed = json.clone();
        change(&mut changed);
        assert!(!validator.is_valid(&changed), "{what}: {changed}");
    }
    let back: contracts::ImageInfo = serde_json::from_value(json).unwrap();
    assert_eq!(back, info);
}

/// A store of the FEM version written before the rename is refused naming what to do.
#[test]
fn a_pre_voxstrata_result_store_is_refused() {
    let mut doc = json("result-meta-minimal.json");
    doc["version"] = serde_json::json!("result/2"); // voxstrata-rename: keep
    let e = ResultMeta::from_value(doc.clone()).unwrap_err().to_string();
    assert_eq!(e, format!("result/2: {}", contracts::PRE_VOXSTRATA_REFUSED)); // voxstrata-rename: keep
    let meta: ResultMeta = serde_json::from_value(doc).unwrap();
    assert!(
        meta.check()
            .unwrap_err()
            .to_string()
            .contains(contracts::PRE_VOXSTRATA_REFUSED)
    );
}

/// The attributes of the voxel contract written before the rename are refused naming what to do.
#[test]
fn a_pre_voxstrata_voxel_meta_is_refused() {
    let meta = contracts::VoxelResultMeta {
        contract: "result/3".into(), // voxstrata-rename: keep
        grid: contracts::GridMeta {
            min_um: [0.0; 3],
            voxel_um: 20.0,
            dims: [2, 2, 2],
        },
        times: vec![0.0],
        fields: vec![],
        properties: vec![],
        mri_level: None,
        provenance: None,
    };
    let e = meta.check().unwrap_err().to_string();
    assert_eq!(e, format!("result/3: {}", contracts::PRE_VOXSTRATA_REFUSED)); // voxstrata-rename: keep
}

/// `result/1` is refused as before the rename, with its own message.
#[test]
fn result_1_is_still_refused_as_before() {
    let e = result_meta("result-meta-bad-version.json").unwrap_err();
    assert_eq!(e, "result/1 is no longer read: rerun with this voxstrata");
}
