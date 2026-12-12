//! The prism check of the runs (goal 3 of the 3D lobules), end to end through the binary: a 3D
//! lobule with straight vessels (no jitter, `testdata/studies/lobules3d/prism.scene.json`, `H` (its
//! `axial.height_um`) = 20 um high) is a prism of the 2D lobule of the same plan and mesh sizes
//! (`prism2d.scene.json`), so the amounts and flows of its run over `H` agree with those of the
//! same study on the 2D lobule: the outlet of a tracer through the central walls and its total mass
//! (`prism_tracer.study.json`), and the S the cells of the SPT model take up
//! (`prism_spt.study.json`), at every output within 1 % of the largest magnitude of the 2D values
//! of it. Each run on one process; each deviation printed as a fraction of its bound, and the time
//! of each run.

mod common;

use std::path::{Path, PathBuf};
use std::time::Instant;

use common::{assert_success, numbers, summary_json, variant, voxstrata};
use contracts::{MeshSource, Scene};
use serde_json::Value;

/// The height of the prism, `axial.height_um` of `prism.scene.json`, in um.
fn height() -> f64 {
    let scene = Scene::load(lobules3d("prism.scene.json")).unwrap();
    let MeshSource::Lobules(spec) = &scene.mesh else {
        panic!("not a lobule scene: {scene:?}");
    };
    spec.axial().height_um
}

/// The bound of each comparison, relative to the largest magnitude of the 2D values.
const BOUND: f64 = 0.01;

/// The file `file` of `testdata/studies/lobules3d`.
fn lobules3d(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies/lobules3d")
        .join(file)
}

/// An empty directory for the files of the test `name`.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("prism")
        .join(name);
    if dir.exists() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The summaries of the study `study` (of `testdata/studies/lobules3d`, on `prism.scene.json`)
/// run on the 2D lobule (`prism2d.scene.json`) and on the 3D one, each on one process in a
/// directory of `dir`, timed.
fn runs(study: &str, dir: &Path) -> [Value; 2] {
    let study = lobules3d(study);
    let planar = variant(&study, dir, "prism2d", |doc| {
        doc["scene"] = Value::from(lobules3d("prism2d.scene.json").display().to_string());
    });
    [("2D", planar), ("3D", study)].map(|(name, study)| {
        let out = dir.join(name);
        let started = Instant::now();
        let run = voxstrata(&[
            "run".to_string(),
            study.display().to_string(),
            "--out".to_string(),
            out.display().to_string(),
        ]);
        assert_success(&run);
        println!("{name} run: {:.1} s", started.elapsed().as_secs_f64());
        summary_json(&out)
    })
}

/// The largest deviation of the 3D values `x3` over `H` from the 2D values `x2` (of the same
/// outputs), as a fraction of the bound, 1 % of the largest magnitude of `x2`; each printed.
fn fraction(name: &str, x2: &[f64], x3: &[f64]) -> f64 {
    assert_eq!(x2.len(), x3.len(), "{name}");
    let bound = BOUND * x2.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let h = height();
    let mut largest = 0.0_f64;
    for (k, (a, b)) in x2.iter().zip(x3).enumerate() {
        let fraction = (b / h - a).abs() / bound;
        println!(
            "{name} [{k}]: 2D {a:.6e}, 3D / H {:.6e}, fraction of the bound {fraction:.4}",
            b / h
        );
        largest = largest.max(fraction);
    }
    println!("{name}: bound {bound:.4e}, largest fraction {largest:.4}");
    largest
}

/// The outlet of the field `field` through the central walls in each interval of outputs of
/// `summary`: minus the advective inflow of its mass balance (the intervals of no length left
/// out).
fn outlet(summary: &Value, field: &str) -> Vec<f64> {
    summary["fields"][field]["mass_balance"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|balance| !balance.is_null())
        .map(|balance| {
            -balance["boundary"]["central_wall"]["advective"]
                .as_f64()
                .unwrap()
        })
        .collect()
}

#[test]
fn prism_tracer_outlet_matches_2d() {
    let dir = scratch("prism_tracer_outlet_matches_2d");
    let [planar, prism] = runs("prism_tracer.study.json", &dir);
    let outlet = fraction(
        "outlet (mM um^2/s)",
        &outlet(&planar, "tracer"),
        &outlet(&prism, "tracer"),
    );
    let mass = |summary: &Value| numbers(&summary["fields"]["tracer"]["total_mass"]);
    let mass = fraction("total mass (mM um^2)", &mass(&planar), &mass(&prism));
    assert!(outlet <= 1.0, "outlet: {outlet:.4} of the bound");
    assert!(mass <= 1.0, "total mass: {mass:.4} of the bound");
}

#[test]
fn prism_spt_uptake_matches_2d() {
    let dir = scratch("prism_spt_uptake_matches_2d");
    let [planar, prism] = runs("prism_spt.study.json", &dir);
    let exchanged = |summary: &Value| numbers(&summary["cells"]["exchanged"]["S"]);
    let uptake = fraction(
        "exchanged S (mM um^2)",
        &exchanged(&planar),
        &exchanged(&prism),
    );
    assert!(uptake <= 1.0, "exchanged S: {uptake:.4} of the bound");
}
