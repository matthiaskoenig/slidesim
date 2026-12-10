//! A voxel run with cells on the CPU ([`voxel::run::run`]): the gadoxetate cell model of the
//! study of set 10 in every tissue voxel, coupled to the transport by Strang splitting. The
//! balance of blood, lumen and cells closes; an output time inside a split step ends it; the
//! splitting's error falls with the square of the split step; and a failed cell model leaves no
//! store.

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use contracts::{Phase, Precision, Scene, Study, VoxelCellLink, VoxelSummary, check_voxels};
use serde_json::{Value, json};
use voxel::VoxelError;
use voxel::run::{DeviceChoice, RunOptions, SUMMARY_FILE, run, run_with};
use voxel::store::RESULT_STORE;
use zarrs::array::Array;
use zarrs::filesystem::FilesystemStore;

use common::bile::bile_study;
use common::cells::{bolus, cells_section, cubic, gadoxetate, spt_cells, study_cells, two_links};
use common::studies::{scratch, shipped_named_study, shipped_study};

/// The threads of the runs.
const THREADS: usize = 4;

/// The edge of a voxel in um.
const VOXEL_UM: f64 = 1000.0;

/// An empty directory for the test `name`.
fn dir(name: &str) -> PathBuf {
    scratch("cells_run", name)
}

/// The shipped study of set 10 in `mode` at 1000 um with the cells of the study of the finite
/// elements, the bolus, the step `dt` s, the split step `split_step` s, the output times
/// `outputs` (to `time.end`, the last) and the curve step `curve_dt` s, in double precision,
/// written into `dir`.
fn cells_study(
    dir: &Path,
    mode: &str,
    dt: f64,
    split_step: f64,
    outputs: &[f64],
    curve_dt: f64,
) -> PathBuf {
    shipped_study(dir, mode, VOXEL_UM, |study| {
        let mut cells = cells_section();
        cells["split_step"] = Value::from(split_step);
        study["cells"] = cells;
        study["time"]["dt"] = Value::from(dt);
        study["time"]["end"] = Value::from(*outputs.last().unwrap());
        study["time"]["outputs"] = Value::from(outputs);
        study["voxel"] = json!({
            "precision": "double",
            "inflow": bolus(mode),
            "curve_dt": curve_dt,
        });
    })
}

/// The total `name` of the store in `out`.
fn total(out: &Path, name: &str) -> Vec<f64> {
    let storage = Arc::new(FilesystemStore::new(out.join(RESULT_STORE)).unwrap());
    let array = Array::open(storage, &format!("/totals/{name}")).unwrap();
    array.retrieve_array_subset(&array.subset_all()).unwrap()
}

/// The ids of the species states the cells store, whose amounts the totals hold as
/// `cells.<state>.amount`.
fn species_states() -> Vec<String> {
    let (model, _) = gadoxetate();
    (model.stored.iter())
        .filter(|&&k| model.species[k])
        .map(|&k| model.source.state_ids[k].clone())
        .collect()
}

/// The largest balance residual in magnitude of the field `ged` of the store in `out`.
fn worst_residual(out: &Path) -> f64 {
    (total(out, "ged.residual").iter()).fold(0.0, |m: f64, r| m.max(r.abs()))
}

#[test]
fn a_coupled_run_closes_its_balance_to_1e_12() {
    // The bolus over 60 s, a split step of 5 s: the agent enters the cells, the balance of the
    // blood, the lumen and the cells closes at every curve time, and every species amount in the
    // cells is finite and not negative.
    let dir = dir("balance");
    let species = species_states();
    assert!(!species.is_empty());
    for mode in ["beads", "trees"] {
        let study = cells_study(&dir, mode, 0.25, 5.0, &[0.0, 20.0, 60.0], 5.0);
        let out = dir.join(mode);
        let summary = run(
            &study,
            &out,
            &RunOptions::new(DeviceChoice::Cpu, Some(THREADS)),
        )
        .unwrap();
        let worst = worst_residual(&out);
        eprintln!("{mode}: the worst residual {worst:.3e}");
        assert!(worst <= 1e-12, "{mode}: {worst}");
        assert_eq!(summary.transport[0].residual, worst, "{mode}");
        let cells = total(&out, "ged.amount.cells");
        assert_eq!(cells.len(), total(&out, "time").len(), "{mode}");
        assert_eq!(cells[0], 0.0, "{mode}: no agent at time 0");
        assert!(*cells.last().unwrap() > 0.0, "{mode}: {cells:?}");
        for state in &species {
            let amounts = total(&out, &format!("cells.{state}.amount"));
            assert!(
                amounts.iter().all(|a| a.is_finite() && *a >= 0.0),
                "{mode}: {state} {amounts:?}"
            );
        }
        let summary_cells = summary.cells.as_ref().expect("the summary has the cells");
        assert_eq!(summary_cells.split_steps, 12, "{mode}");
        assert_eq!(
            summary_cells.links,
            [VoxelCellLink {
                field: "ged".into(),
                species: "ged_ext".into(),
                phase: Phase::Blood,
                closes: true,
            }],
            "{mode}"
        );
        assert!(summary_cells.steps_accepted > 0, "{mode}");
        assert!(summary.phases.cells > 0.0, "{mode}");
    }
}

#[test]
fn agent_in_the_cells_at_time_0_counts_in_the_balance() {
    // The hepatocytes hold 0.2 mM of the agent at time 0 and the blood none, nothing flows in:
    // the amount in the cells at time 0 is part of the balance's start, which closes while the
    // cells give agent to the blood.
    let dir = dir("cells-at-time-0");
    let (spec, study_dir) = study_cells();
    let sbml = std::fs::read_to_string(study_dir.join(&spec.model)).unwrap();
    let liver = r#"id="ged" name="Gd-EOB-DTPA (liver)" compartment="Vli" initialConcentration="0""#;
    assert_eq!(sbml.matches(liver).count(), 1);
    let model = dir.join("loaded.xml");
    std::fs::write(
        &model,
        sbml.replace(liver, &liver.replace("=\"0\"", "=\"0.2\"")),
    )
    .unwrap();
    let study = shipped_study(&dir, "beads", VOXEL_UM, |study| {
        let mut cells = cells_section();
        cells["model"] = Value::from(model.display().to_string());
        study["cells"] = cells;
        study["fields"][0]["boundaries"] = json!([
            {"tag": "A_terminal", "dirichlet": 0.0},
            {"tag": "P_terminal", "dirichlet": 0.0}
        ]);
        study["time"]["end"] = Value::from(20.0);
        study["time"]["outputs"] = json!([0.0, 20.0]);
        study["voxel"] = json!({"precision": "double", "curve_dt": 5.0});
    });
    let out = dir.join("out");
    run(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cpu, Some(THREADS)),
    )
    .unwrap();
    let cells = total(&out, "ged.amount.cells");
    let blood = total(&out, "ged.amount.blood");
    assert!(cells[0] > 0.0 && blood[0] == 0.0, "{cells:?} {blood:?}");
    assert!(
        blood[4] > 0.0,
        "the cells gave no agent to the blood: {blood:?}"
    );
    let worst = worst_residual(&out);
    eprintln!("the worst residual {worst:.3e}, the cells {cells:?}, the blood {blood:?}");
    assert!(worst <= 1e-12, "{worst}");
}

/// The steps of the transport's rest rule from `t0` s to `t1` s at the step `dt` s
/// ([`voxel::transport::Transport::advance`]): whole steps, then a rest of at most a step in one
/// step and a rest of one to two steps in two.
fn rest_rule_steps(t0: f64, t1: f64, dt: f64) -> u64 {
    let mut steps = 0;
    let mut k = 0u64;
    loop {
        let rest = t1 - (t0 + k as f64 * dt);
        if rest <= 0.0 {
            return steps;
        }
        if rest <= dt * (1.0 + 1e-9) {
            return steps + 1;
        }
        if rest < 2.0 * dt {
            return steps + 2;
        }
        steps += 1;
        k += 1;
    }
}

#[test]
fn outputs_inside_a_split_step_end_it() {
    // Output times at 0.3 s and 1.7 s inside the first split step of 5 s, at a step of 0.25 s:
    // each ends its split step, whose halves advance by the transport's rest rule (no sliver,
    // no step above the step), the cells run over the shortened split steps, and the balance
    // closes. The split steps and the transport's steps the test counts from the stops.
    let dir = dir("outputs-inside");
    let (dt, split_step, outputs) = (0.25, 5.0, [0.0, 0.3, 1.7, 5.0]);
    let study = cells_study(&dir, "beads", dt, split_step, &outputs, 5.0);
    let out = dir.join("out");
    let summary = run(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cpu, Some(THREADS)),
    )
    .unwrap();
    assert_eq!(total(&out, "time"), outputs);
    let (mut split_steps, mut steps) = (0u64, 0u64);
    for stop in outputs.windows(2) {
        // Split steps at the multiples of the split step from time 0, the stop ending the last.
        let (mut t, to) = (stop[0], stop[1]);
        while t < to {
            let next = ((t / split_step + 1e-9).floor() + 1.0) * split_step;
            let end = if next >= to - 1e-9 * split_step {
                to
            } else {
                next
            };
            let half = t + 0.5 * (end - t);
            steps += rest_rule_steps(t, half, dt) + rest_rule_steps(half, end, dt);
            split_steps += 1;
            t = end;
        }
    }
    let transport = &summary.transport[0];
    assert_eq!((transport.dt, transport.steps), (dt, steps));
    let cells = summary.cells.as_ref().expect("the summary has the cells");
    assert_eq!((split_steps, cells.split_steps), (3, 3));
    let worst = worst_residual(&out);
    eprintln!("the worst residual {worst:.3e}, {steps} steps");
    assert!(worst <= 1e-12, "{worst}");
    assert_eq!(transport.residual, worst);
    assert!(*total(&out, "ged.amount.cells").last().unwrap() > 0.0);
}

#[test]
fn the_split_error_falls_with_the_split_step() {
    // Strang splitting is of second order: the amount in the cells at 20 s at the split steps 2,
    // 1, 0.5 and 0.25 s of a bolus rising over 2 s, the differences of successive ones `d(S) =
    // A(S) - A(S / 2)` fall by at least 2.8 per halving of the split step (log2 >= 1.5; Lie
    // splitting, the cells after the whole step of the transport, gives 1). The differences
    // need no reference run, whose own error would bias the finest pair. At a step of 0.125 s
    // every half of a split step is whole steps of the transport, the same steps at every split
    // step; the output times cut no split step.
    let dir = dir("strang-order");
    let cells_at_end = |split_step: f64| {
        let study = cells_study(&dir, "trees", 0.125, split_step, &[0.0, 20.0], 20.0);
        // The bolus rising over its first 2 s: its jump at time 0 lowers the order at the
        // coarsest split step (log2 1.36 there, measured).
        let mut doc: Value =
            serde_json::from_str(&std::fs::read_to_string(&study).unwrap()).unwrap();
        for table in doc["voxel"]["inflow"].as_array_mut().unwrap() {
            table["points"] = json!([[0.0, 0.0], [2.0, 0.5], [20.0, 0.5], [21.0, 0.0]]);
        }
        std::fs::write(&study, doc.to_string()).unwrap();
        let out = dir.join(format!("split-{split_step}"));
        let summary = run(
            &study,
            &out,
            &RunOptions::new(DeviceChoice::Cpu, Some(THREADS)),
        )
        .unwrap();
        assert_eq!(summary.transport[0].steps, 160);
        let worst = worst_residual(&out);
        assert!(worst <= 1e-12, "split step {split_step}: {worst}");
        *total(&out, "ged.amount.cells").last().unwrap()
    };
    let amounts: Vec<f64> = [2.0, 1.0, 0.5, 0.25].map(cells_at_end).into();
    let differences: Vec<f64> = amounts.windows(2).map(|a| a[0] - a[1]).collect();
    // Signed: a difference changing sign gives no order (NaN), which fails.
    let orders: Vec<f64> = (differences.windows(2))
        .map(|d| (d[0] / d[1]).log2())
        .collect();
    eprintln!("amounts {amounts:?}, differences {differences:?}, log2 {orders:.3?}");
    for order in &orders {
        assert!(
            *order >= 1.5,
            "differences {differences:?}, log2 {orders:?}"
        );
    }
}

#[test]
fn the_cells_leave_the_other_fields_alone() {
    // A second field beside the one the cells take up: its totals with the cells are bitwise
    // those of the run without them, since it advances from stop to stop as without cells and
    // never to the ends of the split steps between them. Curve times every two split steps (10
    // s) and an output time at 12.1 s, off the grid of the transport's step: from 12.1 s an
    // end of a split step at 15 s would shorten a step of the transport there.
    let dir = dir("other-field");
    let two_fields = |cells: bool| {
        let mut study = cells_study(&dir, "beads", 0.25, 5.0, &[0.0, 12.1, 20.0], 10.0);
        let mut doc: Value =
            serde_json::from_str(&std::fs::read_to_string(&study).unwrap()).unwrap();
        let mut other = doc["fields"][0].clone();
        other["id"] = Value::from("other");
        doc["fields"].as_array_mut().unwrap().push(other);
        let mut inflow = doc["voxel"]["inflow"].as_array().unwrap().clone();
        for table in inflow.clone() {
            let mut table = table.clone();
            table["field"] = Value::from("other");
            inflow.push(table);
        }
        doc["voxel"]["inflow"] = Value::from(inflow);
        if !cells {
            doc.as_object_mut().unwrap().remove("cells");
        }
        let name = if cells { "with-cells" } else { "without-cells" };
        study.set_file_name(format!("{name}.study.json"));
        std::fs::write(&study, doc.to_string()).unwrap();
        let out = dir.join(name);
        let summary = run(
            &study,
            &out,
            &RunOptions::new(DeviceChoice::Cpu, Some(THREADS)),
        )
        .unwrap();
        (summary, out)
    };
    let (with, with_out) = two_fields(true);
    let (without, without_out) = two_fields(false);
    assert_eq!(with.transport[1].steps, without.transport[1].steps);
    assert_eq!(with.transport[1].residual, without.transport[1].residual);
    let mut names = vec!["amount.blood", "amount.lumen", "continuity", "residual"]
        .into_iter()
        .map(String::from)
        .collect::<Vec<_>>();
    for tag in ["A_terminal", "P_terminal", "V_terminal"] {
        names.push(format!("inflow.{tag}"));
        names.push(format!("outflow.{tag}"));
    }
    for name in names {
        let bits = |out: &Path| -> Vec<u64> {
            (total(out, &format!("other.{name}")).iter())
                .map(|v| v.to_bits())
                .collect()
        };
        assert_eq!(bits(&with_out), bits(&without_out), "other.{name}");
    }
    // The field the cells take up does change.
    let blood = |out: &Path| total(out, "ged.amount.blood");
    assert_ne!(blood(&with_out), blood(&without_out));
}

#[test]
fn a_failed_cell_model_leaves_no_store() {
    // A cell model whose state grows without bound within a split step in every voxel: the run
    // fails with the error of the cell step after it has created its store, and leaves neither
    // the store nor a summary behind.
    let dir = dir("failed-model");
    let model = dir.join("cubic.xml");
    std::fs::write(&model, cubic(1e6)).unwrap();
    let study = shipped_study(&dir, "beads", VOXEL_UM, |study| {
        study["cells"] = json!({
            "model": model.display().to_string(),
            "time_unit_s": 60.0,
            "species": [{"species": "S", "field": "ged"}],
            "volumes": {"blood": "Vb", "cells": "Vc"},
            "parameters": [],
            "split_step": 5.0,
        });
        study["time"]["end"] = Value::from(5.0);
        study["time"]["outputs"] = json!([0.0, 5.0]);
        study["voxel"] = json!({"precision": "double", "curve_dt": 5.0});
    });
    let out = dir.join("out");
    let created = AtomicBool::new(false);
    let error = run_with(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cpu, Some(THREADS)),
        |store| {
            created.store(store.is_dir(), Ordering::Relaxed);
        },
    )
    .unwrap_err();
    eprintln!("{error}");
    assert!(
        matches!(&error, VoxelError::CellStep { t0, t1, .. } if *t0 == 0.0 && *t1 == 5.0),
        "{error:?}"
    );
    assert!(created.load(Ordering::Relaxed), "the run created no store");
    assert!(
        !out.join(RESULT_STORE).exists(),
        "the failed run left its store"
    );
    assert!(
        !out.join(SUMMARY_FILE).exists(),
        "the failed run left a summary"
    );
}

/// The summary of a run with cells reads back as `voxel-summary/2`.
#[test]
fn the_summary_of_a_run_with_cells_reads_back() {
    let dir = dir("summary");
    let study = cells_study(&dir, "beads", 0.25, 5.0, &[0.0, 5.0], 5.0);
    let out = dir.join("out");
    let summary = run(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cpu, Some(THREADS)),
    )
    .unwrap();
    let text = std::fs::read_to_string(out.join(SUMMARY_FILE)).unwrap();
    let read: VoxelSummary = serde_json::from_str(&text).unwrap();
    assert_eq!(read, summary);
    let cells = summary.cells.expect("the summary has the cells");
    let (model, _) = gadoxetate();
    let ids = &model.source.state_ids;
    let stored: Vec<&String> = model.stored.iter().map(|&k| &ids[k]).collect();
    let laws: Vec<Vec<&String>> = (model.laws.iter())
        .map(|law| law.states.iter().map(|&(k, _)| &ids[k]).collect())
        .collect();
    assert_eq!(cells.states.iter().collect::<Vec<_>>(), stored);
    let read: Vec<Vec<&String>> = cells.laws.iter().map(|l| l.iter().collect()).collect();
    assert_eq!(read, laws);
    assert_eq!((cells.split_step, cells.split_steps), (5.0, 1));
    assert_eq!((cells.rtol, cells.atol), (model.rtol, model.atol));
    assert!(
        cells.projection.is_finite() && cells.projection >= 0.0,
        "{}",
        cells.projection
    );
    assert!(
        cells.timings.setup > 0.0 && cells.timings.steps > 0.0,
        "{:?}",
        cells.timings
    );
    assert!(
        cells.model.ends_with("gdeobdtpa_liver.xml"),
        "{}",
        cells.model
    );
}

#[test]
fn the_shipped_cell_studies_run_on_the_cpu_at_1000_um() {
    // The shipped cell studies of set 10, beads and trees, at 1000 um over their first 30 s, as
    // they ship (a constant infusion of 0.5 mM, the cells in single precision at rtol 1e-4, the
    // CPU computing in double) but for the MRI's level: 1, the coarsest at 1000 um, where the
    // studies' 2 needs a finer grid. The balance of the blood, the lumen and the cells closes;
    // the MRI curve of each region is finite, flat until the agent reaches the region and rising
    // from then on; and the periportal box, around an arterial bead or terminal, is brighter than
    // the pericentral one, around a venous one, at every curve time after 0.
    let dir = dir("shipped");
    for mode in ["beads", "trees"] {
        let name = format!("vessels_10_ged_{mode}_cells");
        // As shipped, at 400 um, the study and its MRI level 2 pass the checks.
        let shipped = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("../../testdata/studies/voxels/{name}.study.json"));
        let shipped = Study::load(&shipped).unwrap();
        check_voxels(&shipped, &Scene::load(&shipped.scene).unwrap()).unwrap();
        assert_eq!(
            shipped.voxel.as_ref().unwrap().mri.as_ref().unwrap().level,
            2
        );
        let study = shipped_named_study(&dir, &name, VOXEL_UM, |study| {
            study["time"]["end"] = Value::from(30.0);
            study["time"]["outputs"] = json!([0.0, 15.0, 30.0]);
            study["voxel"]["mri"]["level"] = Value::from(1);
        });
        let out = dir.join(mode);
        let summary = run(
            &study,
            &out,
            &RunOptions::new(DeviceChoice::Cpu, Some(THREADS)),
        )
        .unwrap();
        let worst = worst_residual(&out);
        eprintln!("{mode}: the worst residual {worst:.3e}");
        assert!(worst <= 1e-12, "{mode}: {worst}");
        assert_eq!(
            total(&out, "time"),
            [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0],
            "{mode}"
        );
        let observation = summary.observation.as_ref().expect("an observation");
        assert_eq!(observation.regions, ["all", "periportal", "pericentral"]);
        assert_eq!(observation.mri_level, Some(1));
        for region in &observation.regions {
            let mri = total(&out, &format!("region.{region}.mri"));
            eprintln!("{mode} {region}: the MRI signal {mri:.4?}");
            assert!(
                mri.iter().all(|s| s.is_finite()),
                "{mode} {region}: {mri:?}"
            );
            let reached = (mri.iter().position(|&s| s > mri[0]))
                .unwrap_or_else(|| panic!("{mode} {region}: no agent within 30 s: {mri:?}"));
            assert!(
                mri[..reached].iter().all(|&s| s == mri[0]),
                "{mode} {region}: {mri:?}"
            );
            assert!(
                mri[reached..].windows(2).all(|w| w[1] > w[0]),
                "{mode} {region}: {mri:?}"
            );
        }
        let periportal = total(&out, "region.periportal.mri");
        let pericentral = total(&out, "region.pericentral.mri");
        assert_eq!(
            periportal[0], pericentral[0],
            "{mode}: the tissue without agent"
        );
        assert!(
            (periportal.iter().zip(&pericentral).skip(1)).all(|(pp, pc)| pp > pc),
            "{mode}: {periportal:?} {pericentral:?}"
        );
    }
}

/// The shipped beads cell study at 1000 um over 5 s with the cells' tolerances and the
/// precision left at their defaults, written into `dir`.
fn default_cells_study(dir: &Path) -> PathBuf {
    shipped_named_study(dir, "vessels_10_ged_beads_cells", VOXEL_UM, |study| {
        let cells = study["cells"].as_object_mut().unwrap();
        cells.remove("rtol");
        cells.remove("atol");
        study["voxel"].as_object_mut().unwrap().remove("precision");
        study["time"]["end"] = Value::from(5.0);
        study["time"]["outputs"] = json!([0.0, 5.0]);
        study["voxel"]["mri"]["level"] = Value::from(1);
    })
}

#[test]
fn a_cells_study_with_default_settings_runs_on_the_cpu() {
    // The defaults are a single precision run and the cells at rtol 1e-6, which single cannot
    // hold; the CPU computes in double whatever the study asks, so it runs the study.
    let dir = dir("defaults");
    let study = default_cells_study(&dir);
    let loaded = Study::load(&study).unwrap();
    assert_eq!(loaded.voxel.as_ref().unwrap().precision, Precision::Single);
    let out = dir.join("out");
    let summary = run(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cpu, Some(THREADS)),
    )
    .unwrap();
    assert_eq!(summary.device.precision, Precision::Double);
    let cells = summary.cells.expect("the summary has the cells");
    assert_eq!((cells.rtol, cells.atol), (1e-6, 1e-9));
    assert!(worst_residual(&out) <= 1e-12);
}

/// The values of every image of the store in `out` at every output time and level 0, by name.
fn images(out: &Path) -> Vec<(String, Vec<f32>)> {
    let storage = Arc::new(FilesystemStore::new(out.join(RESULT_STORE)).unwrap());
    let fields = out.join(RESULT_STORE).join("fields");
    let mut names: Vec<String> = (std::fs::read_dir(&fields).unwrap())
        .map(|e| e.unwrap().file_name().to_str().unwrap().to_string())
        .filter(|name| fields.join(name).is_dir())
        .collect();
    names.sort();
    (names.into_iter())
        .map(|name| {
            let array = Array::open(storage.clone(), &format!("/fields/{name}/0")).unwrap();
            let values: Vec<f32> = array.retrieve_array_subset(&array.subset_all()).unwrap();
            (name, values)
        })
        .collect()
}

#[test]
fn a_bile_study_with_cells_balances_to_1e_12() {
    // Set 10 trees at 1000 um with the bile phase, the variant of the bile phase linked to the
    // blood's field ged and the bile's field ged_bile, the bolus, 300 s in double on the CPU:
    // the balance of the law over both fields and the cells (blood, lumen, cells, bile, B's
    // lumen; inflow at A and P, outflow at V and B, both continuities) closes at every curve
    // time, the bile's field reporting none of its own; the cells excrete into the bile, which
    // leaves at B's root; and no concentration of any field or state is negative.
    let dir = dir("bile");
    let (spec, study_dir) = two_links();
    let model = study_dir.join(&spec.model).canonicalize().unwrap();
    let study = bile_study(&dir, VOXEL_UM, 0.0, &[0.0, 60.0, 300.0], |study| {
        let mut cells = cells_section();
        cells["model"] = Value::from(model.display().to_string());
        cells["species"] = serde_json::to_value(&spec.species).unwrap();
        cells["volumes"]["bile"] = Value::from("Vbi");
        cells["split_step"] = Value::from(5.0);
        study["cells"] = cells;
        study["voxel"] = json!({
            "precision": "double",
            "inflow": bolus("trees"),
            "curve_dt": 10.0,
        });
    });
    let out = dir.join("run");
    let summary = run(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cpu, Some(THREADS)),
    )
    .unwrap();
    let worst = worst_residual(&out);
    eprintln!("the worst residual of the law over both fields and the cells {worst:.3e}");
    let fields: Vec<&str> = summary.transport.iter().map(|t| t.field.as_str()).collect();
    assert_eq!(fields, ["ged", "ged_bile"]);
    assert_eq!(summary.transport[0].residual, worst);
    assert_eq!(
        summary.transport[1].residual, worst,
        "the bile's is the blood's"
    );
    let store = out.join(RESULT_STORE).join("totals");
    assert!(
        !store.join("ged_bile.residual").exists(),
        "no residual of its own"
    );
    let excreted = total(&out, "ged_bile.outflow.B_root");
    let in_bile = total(&out, "ged_bile.amount.bile");
    eprintln!(
        "in the bile at the end {:.6e}, excreted {:.6e} mM um^3",
        in_bile.last().unwrap(),
        excreted.last().unwrap()
    );
    assert!(*in_bile.last().unwrap() > 0.0, "the cells excreted nothing");
    assert!(*excreted.last().unwrap() > 0.0, "nothing left at B's root");
    let cells = summary.cells.as_ref().expect("the summary has the cells");
    let links: Vec<(&str, &str, Phase, bool)> = (cells.links.iter())
        .map(|l| (l.field.as_str(), l.species.as_str(), l.phase, l.closes))
        .collect();
    assert_eq!(
        links,
        [
            ("ged", "ged_ext", Phase::Blood, true),
            ("ged_bile", "ged_bi", Phase::Bile, false)
        ]
    );
    assert_eq!(cells.states, ["tsim", "ged"]);
    for name in [
        "ged.amount.cells",
        "cells.ged.amount",
        "ged_bile.amount.lumen",
    ] {
        let values = total(&out, name);
        assert!(
            values.iter().all(|a| a.is_finite() && *a >= 0.0),
            "{name}: {values:?}"
        );
    }
    let images = images(&out);
    let names: Vec<&str> = images.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["cells.ged", "ged", "ged_bile"]);
    for (name, values) in &images {
        let least = (values.iter())
            .filter(|v| !v.is_nan())
            .fold(f32::INFINITY, |m, &v| m.min(v));
        eprintln!("{name}: the least value {least:e}");
        assert!(least >= 0.0, "{name}: {least}");
    }
    assert!(worst <= 1e-12, "{worst:e}");
}

/// Set 10 beads at 1000 um with the SPT model of the lobule studies, S_ext linked to the field S
/// and P_ext to P (`pattern` 7, `protein_ext` 1), S at 5 mM and P at 0 at A_terminal and
/// P_terminal, to `end` s at the step `dt` s and split steps of `split` s, curves every `curve`
/// s, on the CPU, in the directory of the test `name`: S closes the law S_ext + S + P + P_ext,
/// so its balance counts the cells and P, to rounding at every curve time; P reports S's balance
/// and has no amount in the cells of its own; the cells make P, which the blood carries.
fn an_spt_run_balances(name: &str, end: f64, dt: f64, split: f64, curve: f64) {
    let dir = dir(name);
    let (spec, study_dir) = spt_cells();
    let model = study_dir.join(&spec.model).canonicalize().unwrap();
    let study = shipped_study(&dir, "beads", VOXEL_UM, |study| {
        let mut cells = serde_json::to_value(&spec).unwrap();
        cells["model"] = Value::from(model.display().to_string());
        cells["split_step"] = Value::from(split);
        study["cells"] = cells;
        // The shipped field, its blood entering at A_terminal and P_terminal at `inflow` mM.
        let field = |id: &str, inflow: f64| {
            let mut field = study["fields"][0].clone();
            field["id"] = Value::from(id);
            for boundary in field["boundaries"].as_array_mut().unwrap() {
                boundary["dirichlet"] = Value::from(inflow);
            }
            field
        };
        study["fields"] = json!([field("S", 5.0), field("P", 0.0)]);
        study["time"]["dt"] = Value::from(dt);
        study["time"]["end"] = Value::from(end);
        study["time"]["outputs"] = json!([0.0, end]);
        study["voxel"] = json!({"precision": "double", "curve_dt": curve});
    });
    let out = dir.join("run");
    let summary = run(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cpu, Some(THREADS)),
    )
    .unwrap();
    let residual = total(&out, "S.residual");
    let worst = residual.iter().fold(0.0f64, |m, r| m.max(r.abs()));
    eprintln!("the worst residual of S's law {worst:.3e}");
    assert_eq!(total(&out, "time").len(), residual.len());
    let store = out.join(RESULT_STORE).join("totals");
    assert!(store.join("S.amount.cells").exists(), "S closes its law");
    assert!(!store.join("P.amount.cells").exists(), "P closes none");
    assert!(
        !store.join("P.residual").exists(),
        "P has no balance of its own"
    );
    let fields: Vec<&str> = summary.transport.iter().map(|t| t.field.as_str()).collect();
    assert_eq!(fields, ["S", "P"]);
    assert_eq!(summary.transport[0].residual, worst);
    assert_eq!(summary.transport[1].residual, worst, "P's is S's");
    let p_blood = total(&out, "P.amount.blood");
    eprintln!(
        "P in the blood at {end} s {:.6e} mM um^3",
        p_blood.last().unwrap()
    );
    assert!(*p_blood.last().unwrap() > 0.0, "the cells made no P");
    let cells = summary.cells.as_ref().expect("the summary has the cells");
    let links: Vec<(&str, &str, bool)> = (cells.links.iter())
        .map(|l| (l.field.as_str(), l.species.as_str(), l.closes))
        .collect();
    assert_eq!(links, [("S", "S_ext", true), ("P", "P_ext", false)]);
    assert!(worst > 0.0 && worst <= 1e-12, "{worst:e}");
}

#[test]
fn an_spt_run_with_two_fields_balances_to_rounding() {
    // 600 s at a step of 0.25 s and split steps of 5 s.
    an_spt_run_balances("spt", 600.0, 0.25, 5.0, 30.0);
}

#[test]
fn a_short_spt_run_with_two_fields_balances_to_rounding() {
    // The fast tier's twin: 120 s at a step of 1 s and split steps of 4 s.
    an_spt_run_balances("spt_short", 120.0, 1.0, 4.0, 20.0);
}

/// The SBML of a cell model whose linked species `S` (in `Vb`) decays at `k Vb [S]`, `k` 0.5 per
/// min, the hepatocytes `Vc` empty: `S` is in no conservation law.
fn decaying() -> String {
    let math = r#"xmlns="http://www.w3.org/1998/Math/MathML""#;
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="decay"><listOfCompartments><compartment id="Vb" size="1" constant="true"/><compartment id="Vc" size="1" constant="true"/></listOfCompartments><listOfSpecies><species id="S" compartment="Vb" initialConcentration="0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/></listOfSpecies><listOfParameters><parameter id="k" value="0.5" constant="true"/></listOfParameters><listOfReactions><reaction id="decay" reversible="false"><listOfReactants><speciesReference species="S" stoichiometry="1" constant="true"/></listOfReactants><kineticLaw><math {math}><apply><times/><ci>k</ci><ci>Vb</ci><ci>S</ci></apply></math></kineticLaw></reaction></listOfReactions></model></sbml>"#
    )
}

#[test]
fn a_field_linked_in_no_law_balances_with_the_cells_exchange() {
    // Set 10 beads at 1000 um, its field ged linked to a species S which decays in the blood: S
    // is in no law, so ged takes what the model leaves in S and the cells take the rest. Its
    // balance counts the amount the cells gave it (`ged.exchanged.cells`, below 0: they took),
    // and closes to rounding at every curve time; without that term it would not close by far.
    let dir = dir("no_law");
    std::fs::write(dir.join("decay.xml"), decaying()).unwrap();
    let model = dir.join("decay.xml");
    let study = shipped_study(&dir, "beads", VOXEL_UM, |study| {
        let mut cells = cells_section();
        cells["model"] = Value::from(model.display().to_string());
        cells["species"] = json!([{"species": "S", "field": "ged"}]);
        cells["volumes"] = json!({"blood": "Vb", "cells": "Vc"});
        cells["parameters"] = json!([]);
        cells["outputs"] = json!([]);
        cells["split_step"] = Value::from(5.0);
        study["cells"] = cells;
        study["time"]["dt"] = Value::from(0.25);
        study["time"]["end"] = Value::from(60.0);
        study["time"]["outputs"] = json!([0.0, 60.0]);
        study["voxel"] = json!({"precision": "double", "curve_dt": 5.0});
    });
    let out = dir.join("run");
    let summary = run(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cpu, Some(THREADS)),
    )
    .unwrap();
    let store = out.join(RESULT_STORE).join("totals");
    assert!(!store.join("ged.amount.cells").exists(), "S closes no law");
    let residual = total(&out, "ged.residual");
    let worst = residual.iter().fold(0.0f64, |m, r| m.max(r.abs()));
    let gave = total(&out, "ged.exchanged.cells");
    // The balance without the cells' exchange, from the totals.
    let tags = ["A_terminal", "P_terminal", "V_terminal"];
    let sum = |what: &str| -> Vec<f64> {
        let mut values = vec![0.0; gave.len()];
        for tag in tags {
            for (v, x) in values
                .iter_mut()
                .zip(total(&out, &format!("ged.{what}.{tag}")))
            {
                *v += x;
            }
        }
        values
    };
    let (inflow, outflow) = (sum("inflow"), sum("outflow"));
    let (blood, lumen) = (
        total(&out, "ged.amount.blood"),
        total(&out, "ged.amount.lumen"),
    );
    let continuity = total(&out, "ged.continuity");
    let last = gave.len() - 1;
    let start = blood[0] + lumen[0];
    let without = (blood[last] + lumen[last] - start - inflow[last] + outflow[last]
        - continuity[last])
        / (start + inflow[last]);
    eprintln!(
        "the worst residual {worst:.3e}; the cells gave {:.6e} of an inflow of {:.6e} mM um^3; \
         the balance without them {without:.3e}",
        gave[last], inflow[last]
    );
    assert_eq!(gave[0], 0.0);
    assert!(
        gave[last] < -1e-3 * inflow[last],
        "the cells took nothing: {gave:?}"
    );
    assert!(without.abs() > 1e-3, "{without:e}");
    assert_eq!(residual.len(), gave.len());
    assert!(worst <= 1e-12, "{worst:e}");
    assert_eq!(summary.transport[0].residual, worst);
    assert!(worst > 0.0, "a residual computed, not one of nothing");
}
