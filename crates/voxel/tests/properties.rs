//! The properties a run writes beside the pressure and the fractions: the tissue's Darcy
//! velocity along each axis and, with the bile phase, the bile's pressure and velocities.

use std::sync::Arc;

use contracts::{PERFUSION_RTOL, Precision};
use serde_json::Value;
use voxel::Device;
use voxel::perfusion;
use voxel::run::{DeviceChoice, RunOptions, run};
use voxel::store::{RESULT_STORE, multiscale};
use zarrs::array::Array;
use zarrs::filesystem::FilesystemStore;

mod common;

use common::{SIGMA, box_with_bead_faces};

/// The velocities' properties of a run, in their order.
const VELOCITIES: [&str; 3] = ["velocity_x", "velocity_y", "velocity_z"];

/// The bile's properties of a run with the bile phase, in their order.
const BILE: [&str; 4] = [
    "pressure_bile",
    "velocity_bile_x",
    "velocity_bile_y",
    "velocity_bile_z",
];

/// The threads of the runs.
const THREADS: usize = 4;

/// The values of the array `path` (`/a/b`) of the store in `out`.
fn store_array(out: &std::path::Path, path: &str) -> Vec<f32> {
    let storage = Arc::new(FilesystemStore::new(out.join(RESULT_STORE)).unwrap());
    let array = Array::open(storage, path).unwrap();
    array.retrieve_array_subset(&array.subset_all()).unwrap()
}

/// The names of the properties of the store in `out` (its root attributes).
fn property_names(out: &std::path::Path) -> Vec<String> {
    let file = out.join(RESULT_STORE).join("zarr.json");
    let root: Value = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    serde_json::from_value(root["attributes"]["voxstrata"]["properties"].clone()).unwrap()
}

/// Asserts that `actual` is within `rel` of `expected` relative to `scale`.
fn assert_near(actual: f64, expected: f64, scale: f64, rel: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= rel * scale,
        "{what}: {actual} against {expected}"
    );
}

#[test]
fn a_uniform_channel_writes_its_analytic_velocity_at_every_level() {
    // A box of 140 x 9 x 5 voxels of 10 um of tissue alone, its voxels of x = 0 held at 1000 Pa
    // and those of the last x at 2000 Pa: the pressure falls linearly towards x = 0, and the
    // Darcy velocity is -sigma dp/dx along x at every voxel not held (NaN in the held ones, which
    // the vessels hold), 0 along y and z. The coarse levels, each voxel the mean of its block
    // weighted by the tissue, hold the same at every voxel with a voxel not held in its block.
    let dims = [140, 9, 5];
    let h = 10.0;
    let (low, high) = (1000.0, 2000.0);
    let problem = box_with_bead_faces(dims, h, low, high);
    let solution = perfusion::solve(
        &problem,
        &Device::Cpu { threads: 1 },
        Precision::Double,
        1e-12,
    )
    .unwrap();
    let u = -SIGMA * (high - low) / ((dims[0] - 1) as f64 * h);
    let levels = contracts::level_dims(dims);
    assert_eq!(levels.len(), 3);
    let tissue = problem.fractions.tissue_values();
    for (axis, expected) in [(0, u), (1, 0.0), (2, 0.0)] {
        let level_0 = perfusion::velocity(&problem, &solution.tissue_pa, axis);
        let coarse = multiscale::coarse_levels(&levels, &level_0, Some(&tissue), 1);
        let all = std::iter::once(&level_0).chain(&coarse);
        for (level, (values, dims)) in all.zip(&levels).enumerate() {
            let mut finite = 0;
            for (n, &v) in values.iter().enumerate() {
                let i = n % dims[0];
                // At level 0 the held voxels are NaN; a coarse voxel is NaN only where its whole
                // block is held, which no block of x = 0 or the last x is with 2 or more x.
                let held = level == 0 && (i == 0 || i + 1 == dims[0]);
                if held {
                    assert!(v.is_nan(), "axis {axis}, level {level}, voxel {n}: {v}");
                    continue;
                }
                assert_near(
                    f64::from(v),
                    expected,
                    u.abs(),
                    1e-6,
                    &format!("axis {axis}, level {level}, voxel {n}"),
                );
                finite += 1;
            }
            assert!(finite > 0, "axis {axis}, level {level}");
        }
    }
}

#[test]
fn a_store_without_bile_has_no_bile_properties() {
    // Set 10 trees at 1000 um over 1 s on the CPU: the store has the pressure, the fractions and
    // the three velocities, each a pyramid, and none of the bile's; the velocity is NaN outside
    // the tissue and finite in it, and somewhere not 0.
    let dir = common::studies::scratch("properties", "blood");
    let study = common::studies::shipped_study(&dir, "trees", 1000.0, |study| {
        study["time"]["end"] = Value::from(1.0);
        study["time"]["outputs"] = serde_json::json!([0.0, 1.0]);
    });
    let out = dir.join("out");
    run(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cpu, Some(THREADS)),
    )
    .unwrap();
    let mut expected = vec!["pressure", "lumen_fraction", "tissue_fraction"];
    expected.extend(VELOCITIES);
    assert_eq!(property_names(&out), expected);
    for name in BILE {
        assert!(
            !out.join(RESULT_STORE)
                .join("properties")
                .join(name)
                .exists()
        );
    }
    let tissue = store_array(&out, "/properties/tissue_fraction/0");
    for name in VELOCITIES {
        let v = store_array(&out, &format!("/properties/{name}/0"));
        assert_eq!(v.len(), tissue.len());
        for (n, (&v, &t)) in v.iter().zip(&tissue).enumerate() {
            assert_eq!(v.is_nan(), t <= 0.0, "{name}, voxel {n}: {v} at tissue {t}");
        }
        assert!(v.iter().any(|&v| v.is_finite() && v != 0.0), "{name}");
        assert!(
            out.join(RESULT_STORE)
                .join(format!("properties/{name}/1"))
                .exists()
        );
    }
}

#[test]
fn the_bile_pressure_property_equals_the_bile_solution() {
    // Set 10 trees at 1000 um with the bile phase over 1 s on the CPU: the store's
    // `pressure_bile` is the bile's solve of the same problem (solved here again, to a tolerance
    // as tight as the run's) and its velocities those of that solution; the blood's properties
    // are there as without the bile.
    let dir = common::studies::scratch("properties", "bile");
    let study = common::bile::bile_study(&dir, 1000.0, 1.0, &[0.0, 1.0], |_| {});
    let out = dir.join("out");
    run(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cpu, Some(THREADS)),
    )
    .unwrap();
    let mut expected = vec!["pressure", "lumen_fraction", "tissue_fraction"];
    expected.extend(VELOCITIES);
    expected.extend(BILE);
    assert_eq!(property_names(&out), expected);

    let (_, _, bile, _) = common::bile::set_10_bile(1000.0);
    let phases = common::bile::set_10_phases(1000.0, bile.secretion_per_s);
    let solved = common::bile::on_threads(1, || {
        perfusion::solve(
            &phases.bile,
            &Device::Cpu { threads: 1 },
            Precision::Double,
            PERFUSION_RTOL,
        )
    })
    .unwrap();
    let stored = store_array(&out, "/properties/pressure_bile/0");
    assert_eq!(stored.len(), solved.tissue_pa.len());
    // The solve's pressures are NaN where the bile has no tissue, and so are the store's.
    let finite = || solved.tissue_pa.iter().copied().filter(|p| p.is_finite());
    let (lo, hi) = finite().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), p| {
        (a.min(p), b.max(p))
    });
    assert!(lo < hi, "{lo} to {hi}");
    let span = (hi - lo).max(hi.abs());
    for (n, (&s, &p)) in stored.iter().zip(solved.tissue_pa.iter()).enumerate() {
        assert_eq!(
            s.is_nan(),
            p.is_nan(),
            "pressure_bile, voxel {n}: {s} against {p}"
        );
        if p.is_finite() {
            assert_near(
                f64::from(s),
                p,
                span,
                1e-6,
                &format!("pressure_bile, voxel {n}"),
            );
        }
    }
    for (axis, name) in BILE[1..].iter().enumerate() {
        let stored = store_array(&out, &format!("/properties/{name}/0"));
        let expected = perfusion::velocity(&phases.bile, &solved.tissue_pa, axis);
        let scale = expected
            .iter()
            .filter(|v| v.is_finite())
            .fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
        assert!(scale > 0.0, "{name}");
        for (n, (&s, &e)) in stored.iter().zip(&expected).enumerate() {
            assert_eq!(s.is_nan(), e.is_nan(), "{name}, voxel {n}: {s} against {e}");
            if e.is_finite() {
                assert_near(
                    f64::from(s),
                    f64::from(e),
                    scale,
                    1e-5,
                    &format!("{name}, voxel {n}"),
                );
            }
        }
    }
}
