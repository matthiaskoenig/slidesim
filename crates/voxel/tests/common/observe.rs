//! The observation's protocols, options, regions and study of the observation tests on the CPU
//! and on CUDA.

use std::path::{Path, PathBuf};

use contracts::{
    CtAgent, CtProtocol, MriAgent, MriProtocol, Precision, Shares, VoxelOptions, VoxelRegion,
};
use serde_json::{Value, json};

use super::cells::{bolus, cells_section};
use super::studies::shipped_study;

/// The field strength of the protocols in T: gadoxetate's r1 in blood 6.4 1/(mM s) there.
pub const FIELD_T: f64 = 3.0;

/// The attenuation of the tissue without agent in HU.
pub const HU0: f64 = 40.0;

/// The CT's HU per mM in the blood, the lumen and the cells.
pub const K: [f64; 3] = [25.0, 27.0, 31.0];

/// The r2* of the MRI's agent in 1/(mM s) in the blood, the lumen and the cells.
pub const R2S: [f64; 3] = [5.0, 6.0, 20.0];

/// The MRI protocol at [`FIELD_T`] and `level` with the agent `ged`, its cell species
/// `cell_species`, the default r1 and the r2* of [`R2S`].
pub fn mri(level: u32, cell_species: Option<&str>) -> MriProtocol {
    MriProtocol {
        level,
        field_t: Some(FIELD_T),
        agents: vec![MriAgent {
            field: "ged".into(),
            cell_species: cell_species.map(String::from),
            r1: Shares::default(),
            r2s: Shares {
                blood: Some(R2S[0]),
                lumen: Some(R2S[1]),
                cells: Some(R2S[2]),
                bile: None,
            },
        }],
        ..MriProtocol::default()
    }
}

/// The CT protocol of [`HU0`] with the agent `ged`, its cell species `cell_species`, of [`K`].
pub fn ct(cell_species: Option<&str>) -> CtProtocol {
    CtProtocol {
        hu0: HU0,
        agents: vec![CtAgent {
            field: "ged".into(),
            cell_species: cell_species.map(String::from),
            k: K,
        }],
    }
}

/// The options of an observation with MRI at `level`, CT and the regions `regions`, the agent's
/// cell species `ged` where `cells`.
pub fn options(level: u32, cells: bool, regions: Vec<VoxelRegion>) -> VoxelOptions {
    let species = cells.then_some("ged");
    VoxelOptions {
        precision: Precision::Double,
        regions,
        mri: Some(mri(level, species)),
        ct: Some(ct(species)),
        ..VoxelOptions::default()
    }
}

/// Four regions of set 10's box of 100 x 100 x 20 mm, cut across bricks and overlapping.
pub fn four_regions() -> Vec<VoxelRegion> {
    let region = |id: &str, min_um: [f64; 3], max_um: [f64; 3]| VoxelRegion {
        id: id.into(),
        min_um,
        max_um,
    };
    vec![
        region("q00", [0.0, 0.0, 0.0], [37_000.0, 41_000.0, 20_000.0]),
        region("q10", [37_000.0, 0.0, 0.0], [100_000.0, 41_000.0, 12_000.0]),
        region(
            "q01",
            [0.0, 41_000.0, 5_000.0],
            [37_000.0, 100_000.0, 20_000.0],
        ),
        region(
            "core",
            [20_000.0, 20_000.0, 4_000.0],
            [80_000.0, 80_000.0, 16_000.0],
        ),
    ]
}

/// The shipped study of set 10 in `mode` at 1000 um with the cells, the bolus, the regions
/// `regions`, MRI at `level` and CT, from 0 to 20 s with outputs at 0, 10 and 20 s, in double,
/// written into `dir`.
pub fn observed_study(dir: &Path, mode: &str, regions: Value, level: u32) -> PathBuf {
    shipped_study(dir, mode, 1000.0, |study| {
        study["cells"] = cells_section();
        study["time"]["end"] = Value::from(20.0);
        study["time"]["outputs"] = json!([0.0, 10.0, 20.0]);
        study["voxel"] = json!({
            "precision": "double",
            "inflow": bolus(mode),
            "curve_dt": 5.0,
            "regions": regions,
            "mri": serde_json::to_value(mri(level, Some("ged"))).unwrap(),
            "ct": serde_json::to_value(ct(Some("ged"))).unwrap(),
        });
    })
}
