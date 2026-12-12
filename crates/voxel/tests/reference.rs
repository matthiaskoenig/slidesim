//! The frozen reference extracts of the explicit transport the implicit sweep replaced (MUSCL
//! faces, Heun's method, multirate steps) under `testdata/voxels/explicit`: their format
//! ([`common::reference`]). They were written while the explicit scheme still ran, each by the
//! commit it names (with `write_the_frozen_explicit_reference_extracts`, then in this file; the
//! commits are d30b805 of PR #42 and 4c0d4de of PR #43, which a squash merge leaves reachable
//! only through the PR's ref); the scheme is gone, the extracts stay, the reference of the
//! accuracy measurements.

use contracts::Precision;

mod common;

use common::reference::{CURVE_DT_S, Case, END_S, Extract, region_names};

/// The production cases ([`Case::PRODUCTION`]) with a frozen extract: the bolus alone. The
/// infusion's run did not get the device memory it needed on hu-gpu and was dropped (the generator
/// still writes it when VOXSTRATA_REFERENCE_CASES names it).
const FROZEN_PRODUCTION: [&str; 1] = ["set10_beads_100um_bolus"];

#[test]
fn the_frozen_extracts_cover_300_s_at_every_second() {
    let times: Vec<f64> = (0..=(END_S / CURVE_DT_S) as u32)
        .map(|k| f64::from(k) * CURVE_DT_S)
        .collect();
    let production = FROZEN_PRODUCTION.map(Case::named);
    for case in Case::ALL.into_iter().chain(production) {
        let path = Extract::path(&case);
        let extract = Extract::load(&path);
        let name = case.name();
        assert_eq!(extract.case, name, "{}", path.display());
        let precision = match case.precision() {
            Precision::Double => "double",
            Precision::Single => "single",
        };
        assert_eq!(extract.precision, precision, "{name}: the precision");
        assert_eq!(extract.times, times, "{name}: the times");
        assert_eq!(
            extract.regions,
            region_names(case.lumen()),
            "{name}: the regions"
        );
        assert_eq!(extract.regions.len(), if case.lumen() { 17 } else { 16 });
        assert_eq!(
            extract.amounts.len(),
            extract.regions.len(),
            "{name}: a row per region"
        );
        assert!(extract.dt_s > 0.0, "{name}: base step {}", extract.dt_s);
        for (region, row) in extract.regions.iter().zip(&extract.amounts) {
            assert_eq!(
                row.len(),
                times.len(),
                "{name}, {region}: an amount per time"
            );
            for (t, a) in times.iter().zip(row) {
                assert!(a.is_finite() && *a >= 0.0, "{name}, {region} at {t} s: {a}");
            }
            if !case.bolus {
                let last = row[row.len() - 1];
                assert!(last > 0.0, "{name}, {region} at {END_S} s: {last}");
            }
        }
    }
}
