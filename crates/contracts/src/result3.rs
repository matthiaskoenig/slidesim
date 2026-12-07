//! `result/3`: the store `result.zarr` of a run of the voxel engine, OME-Zarr 0.5 multiscale
//! images of the voxel grid on Zarr v3.
//!
//! Its root attributes are `{"slidesim": <Result3Meta>}`. `docs/contracts.md` has the layout of
//! the store: the images `fields/<name>` (`t, z, y, x`) and `properties/<name>` (`z, y, x`), each
//! a pyramid of float32 levels in shards of 4 x 4 x 4 chunks of 64^3 voxels, the vessel pieces
//! `vessels/*` and the time courses `totals/*`.

use std::collections::HashSet;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::ContractError;

/// The contract of the store, the value of [`Result3Meta::contract`].
pub const RESULT_3_CONTRACT: &str = "result/3";

/// The voxel grid of a store, as `voxel::Grid` holds it: voxel `(i, j, k)` spans `min_um + [i, i
/// + 1) * voxel_um` along x, and alike along y and z.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GridMeta {
    /// The lower corner of the grid's box in um, x, y and z.
    pub min_um: [f64; 3],
    /// The edge of a voxel in um, > 0.
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub voxel_um: f64,
    /// The number of voxels along x, y and z, each at least 1. The arrays of the store run z, y,
    /// x: level 0 of an image is `[dims[2], dims[1], dims[0]]`.
    #[schemars(inner(range(min = 1)))]
    pub dims: [usize; 3],
}

/// The root attributes of a `result/3` store, under the key `slidesim`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Result3Meta {
    /// The contract, exactly `result/3`.
    #[schemars(extend("const" = "result/3"))]
    pub contract: String,
    /// The voxel grid of every image.
    pub grid: GridMeta,
    /// The output times in s, strictly increasing: the indices along `t` of every field.
    pub times: Vec<f64>,
    /// The names of the images `fields/<name>`, which change over time, in order: the study's
    /// fields, then with cells `cells.<state>` per species state the cells store, then `mri` and
    /// `ct` where the study has those protocols.
    pub fields: Vec<String>,
    /// The names of the images `properties/<name>`, fixed over the run, in order.
    pub properties: Vec<String>,
    /// The level of the image `fields/mri` that is the MRI volume (its voxel `2^m` voxels of the
    /// grid on a side), one of the grid's levels ([`crate::level_dims`]); `None` (`null`) without
    /// the image.
    pub mri_level: Option<u32>,
}

impl Result3Meta {
    /// Whether the attributes are those of a `result/3` store: the contract, a grid of positive
    /// voxel size and dims and a finite corner, finite output times strictly increasing, and the
    /// names of the fields and of the properties each unique among them, none empty and none
    /// holding `/` (a name is a node of the store), no field named as an array of the vessel
    /// pieces (`start`, `end`, `radius`, `tree`, `flow`), beside which `vessels/<field>` holds
    /// its lumen concentrations, and an `mri_level` exactly beside the image `mri`, at most the
    /// coarsest level of the grid.
    ///
    /// Errors: [`ContractError::UnsupportedVersion`] for another contract,
    /// [`ContractError::Invalid`] naming what is wrong otherwise.
    pub fn check(&self) -> Result<(), ContractError> {
        if self.contract != RESULT_3_CONTRACT {
            return Err(ContractError::UnsupportedVersion {
                found: self.contract.clone(),
                expected: RESULT_3_CONTRACT,
            });
        }
        let GridMeta {
            min_um,
            voxel_um,
            dims,
        } = self.grid;
        if !(voxel_um.is_finite() && voxel_um > 0.0) {
            return Err(invalid(format!(
                "grid.voxel_um must be finite and > 0, got {voxel_um}"
            )));
        }
        if !min_um.iter().all(|x| x.is_finite()) {
            return Err(invalid(format!(
                "grid.min_um must be finite, got {min_um:?}"
            )));
        }
        if dims.contains(&0) {
            return Err(invalid(format!(
                "grid.dims must be at least 1 each, got {dims:?}"
            )));
        }
        if let Some(t) = self.times.iter().find(|t| !t.is_finite()) {
            return Err(invalid(format!("times must be finite, got {t}")));
        }
        if let Some(w) = self.times.windows(2).find(|w| w[0] >= w[1]) {
            return Err(invalid(format!(
                "times must be strictly increasing, got {} after {}",
                w[1], w[0]
            )));
        }
        for (what, names) in [("fields", &self.fields), ("properties", &self.properties)] {
            let mut seen = HashSet::new();
            for name in names {
                if name.is_empty() || name.contains('/') {
                    return Err(invalid(format!(
                        "{what}: '{name}' is no name of a node of the store (empty, or holding \
                         '/')"
                    )));
                }
                if !seen.insert(name.as_str()) {
                    return Err(invalid(format!("{what}: '{name}' is named twice")));
                }
            }
        }
        // A field's lumen concentrations are `vessels/<field>`, beside the pieces' arrays.
        if let Some(name) = (self.fields.iter()).find(|f| VESSEL_ARRAYS.contains(&f.as_str())) {
            return Err(invalid(format!(
                "fields: '{name}' is the name of an array of the vessel pieces, {VESSEL_ARRAYS:?}, \
                 beside which vessels/<field> holds a field's lumen concentrations"
            )));
        }
        let has_mri = self.fields.iter().any(|f| f == "mri");
        if has_mri && self.mri_level.is_none() {
            return Err(invalid(
                "fields: the image 'mri' without an mri_level, the level that is the MRI volume"
                    .into(),
            ));
        }
        if let Some(m) = self.mri_level {
            if !has_mri {
                return Err(invalid(format!(
                    "mri_level {m}: the fields have no image 'mri' whose level it names"
                )));
            }
            let coarsest = crate::level_dims(dims).len() - 1;
            if m as usize > coarsest {
                return Err(invalid(format!(
                    "mri_level {m} is above the coarsest level {coarsest} of the grid"
                )));
            }
        }
        Ok(())
    }
}

/// The arrays of the vessel pieces in `vessels` of a `result/3` store, which no field may be
/// named as: a field's lumen concentrations are `vessels/<field>` beside them. [`Result3Meta`]
/// refuses such a field, and so does [`crate::check_voxels`], before a run reads the vessel set
/// or touches its outputs.
pub const VESSEL_ARRAYS: [&str; 5] = ["start", "end", "radius", "tree", "flow"];

fn invalid(message: String) -> ContractError {
    ContractError::Invalid(format!("result/3 attributes: {message}"))
}

/// The JSON schema of [`Result3Meta`], the attributes under the root key `slidesim`.
pub fn schema_result3() -> serde_json::Value {
    serde_json::to_value(schemars::schema_for!(Result3Meta)).expect("schema is JSON")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta() -> Result3Meta {
        Result3Meta {
            contract: RESULT_3_CONTRACT.into(),
            grid: GridMeta {
                min_um: [0.0, -1.0, 2.0],
                voxel_um: 10.0,
                dims: [3, 4, 5],
            },
            times: vec![0.0, 1.0],
            fields: vec!["ged".into()],
            properties: vec!["pressure".into(), "tissue_fraction".into()],
            mri_level: None,
        }
    }

    /// A change of the attributes.
    type Change = fn(&mut Result3Meta);

    #[test]
    fn attributes_of_another_contract_or_with_bad_values_are_refused() {
        meta().check().unwrap();
        let cases: [(&str, Change); 8] = [
            ("result/2", |m| m.contract = "result/2".into()),
            ("voxel_um", |m| m.grid.voxel_um = 0.0),
            ("min_um", |m| m.grid.min_um[1] = f64::NAN),
            ("dims", |m| m.grid.dims[2] = 0),
            ("strictly increasing", |m| m.times = vec![1.0, 1.0]),
            ("'a/b'", |m| m.fields = vec!["a/b".into()]),
            ("named twice", |m| m.properties.push("pressure".into())),
            ("an array of the vessel pieces", |m| {
                m.fields.push("flow".into())
            }),
        ];
        for (needle, change) in cases {
            let mut m = meta();
            change(&mut m);
            let e = m.check().unwrap_err().to_string();
            assert!(e.contains(needle), "{needle}: {e}");
        }
    }
}
