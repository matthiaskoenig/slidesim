//! `result/4`: what a viewer reads from a run (`result.zarr`), of a 2D or a 3D mesh.
//!
//! The store is a Zarr v3 group with zstd compression; its root attributes are [`ResultMeta`].
//! All coordinates are um, concentrations mM. A time index `t < written` is complete and
//! readable alone. `dim` is the dimension of the mesh, `dimension` of the attributes: 2
//! (triangles) or 3 (tetrahedra).
//!
//! | Array | dtype | shape | chunks | Meaning |
//! | --- | --- | --- | --- | --- |
//! | `time` | f64 | `[T]` | all | output times in s |
//! | `mesh/vertices` | f64 | `[V, dim]` | all | vertex coordinates in um |
//! | `mesh/cells` | u32 | `[N, dim + 1]` | all | vertex indices of each triangle (counterclockwise) or tetrahedron (positive volume) |
//! | `mesh/element` | u64 | `[N]` | all | coarse element id of each finest cell |
//! | `mesh/tags/<name>` | u32 | `[k]` | all | a tag of the cells (`dim == dimension`): their indices |
//! | `mesh/facets/<name>` | u32 | `[k, dim]` | all | a tag of the facets (`dim == dimension - 1`): the vertex indices of each facet |
//! | `fields/<id>` | f64 | `[T, V]` | `[1, V]` | P1 nodal values on the finest mesh |
//! | `cells/element` | u64 | `[C]` | all | coarse element ids holding cells |
//! | `cells/<value>` | f64 | `[T, C]` | `[1, C]` | per-element cell value |
//! | `extents/fields/<id>` | f64 | `[T, 2]` | `[T, 2]` | the smallest and the largest finite value of `fields/<id>` per output time |
//! | `extents/cells/<value>` | f64 | `[T, 2]` | `[T, 2]` | the same of `cells/<value>` |
//! | `raster/<field>/<level>` | f32 | `[T, rows, cols]` | `[1, 256, 256]` | optional, 2D only; NaN outside the mesh; level k+1 is the mean of the valid pixels of 2 x 2 of level k |
//!
//! Element ids are partition independent: `Mesh::element_ids` numbers the coarse cells of the
//! undistributed mesh; the id of a finest cell is `(coarse << (dim * level)) | child bits`. The
//! cells of `mesh/cells` are sorted by that fine id, the vertices are numbered by first
//! appearance in that order, and `mesh/element` holds the coarse id of each cell.
//!
//! Each cell starts at its vertex with the smallest coordinates (by x, then y, then z); a
//! triangle runs counterclockwise, a tetrahedron `[a, b, c, d]` has a positive volume, `(b - a)
//! x (c - a) . (d - a)`. A tag of the cells holds their indices ascending; a tag of the facets
//! holds each facet as its vertex indices ascending, the facets ascending. A tag of a lower
//! dimension (points; in 3D also edges) is not written: no array and no entry of `tags`.
//! `cells/element` is ascending; a study without cells has an empty `cells/element` (shape
//! `[0]`) and no `cells/<value>`. `study` and `scene` are the file names of the study and its
//! scene, without directories. The extents of an array are one chunk of all `T` rows, replaced
//! whole at each output time. The rows of `fields/<id>`, `cells/<value>` and their extents hold
//! the fill value NaN until their output time is written; an output time without a finite value
//! has the extent `[NaN, NaN]`. The mesh is limited to about 40 million finest cells: the writer
//! gathers it onto process 0, and MPI counts the bytes in a 32-bit integer.
//!
//! `written` is the number of output times reached so far; in a finished run `complete` is true
//! and `written == times.len()`. The live API (`wasm/js/voxstrata.d.ts`) says the same: a created
//! simulation has `written == 1` (the initial state at `times[0]`), each step reaches one more.
//!
//! A store of `result/1` (2D only, before this version) is refused: rerun the study. A store
//! written before the rename to voxstrata is refused too.

use std::collections::HashSet;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{ContractError, PRE_VOXSTRATA_REFUSED, Slide};

pub const RESULT_VERSION: &str = "result/4";

/// The version before [`RESULT_VERSION`], refused with [`RESULT_1_REFUSED`].
const RESULT_VERSION_1: &str = "result/1";

/// The version of the finite elements before the rename to voxstrata, refused with
/// [`crate::PRE_VOXSTRATA_REFUSED`].
const RESULT_VERSION_2: &str = "result/2"; // voxstrata-rename: keep

/// The refusal of a store of [`RESULT_VERSION_1`]: what to do.
const RESULT_1_REFUSED: &str = "result/1 is no longer read: rerun with this voxstrata";

/// The root attributes of `result.zarr`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResultMeta {
    /// Contract version, exactly `result/4`.
    #[schemars(extend("const" = "result/4"))]
    pub version: String,
    /// The study file the run was made from.
    pub study: String,
    /// The scene file of the study.
    pub scene: String,
    /// The dimension of the mesh: 2 (triangles) or 3 (tetrahedra).
    #[schemars(range(min = 2, max = 3))]
    pub dimension: u32,
    /// Uniform refinements of the mesh beyond the coarse one.
    pub refinements: u32,
    /// Output times in s, strictly increasing; the length of the `time` array.
    pub times: Vec<f64>,
    /// Number of time indices written so far; indices below it are complete.
    pub written: usize,
    /// Whether the run finished, then `written == times.len()`.
    pub complete: bool,
    /// The fields stored under `fields/<id>`.
    pub fields: Vec<ResultField>,
    /// The per-element cell values stored under `cells/<value>`.
    pub cell_values: Vec<String>,
    /// The tags stored under `mesh/tags/<name>` (of the cells) and `mesh/facets/<name>` (of the
    /// facets), sorted by name.
    pub tags: Vec<ResultTag>,
    /// The raster pyramid under `raster/`, when written (2D only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raster: Option<RasterMeta>,
    /// The slide whose um frame the scene, and so the result, uses; copied from the scene.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slide: Option<Slide>,
    /// The store has the group `flow`, the steady perfusion (absent: false).
    #[serde(default, skip_serializing_if = "is_false")]
    pub flow: bool,
    /// The store has the group `vessels`, the vessel trees (absent: false).
    #[serde(default, skip_serializing_if = "is_false")]
    pub vessels: bool,
    /// The store has the group `properties`, the fixed properties (absent: false).
    #[serde(default, skip_serializing_if = "is_false")]
    pub properties: bool,
    /// The store has the group `totals`, the totals over time (absent: false).
    #[serde(default, skip_serializing_if = "is_false")]
    pub totals: bool,
    /// The store has the group `run`, the run information (absent: false).
    #[serde(default, skip_serializing_if = "is_false")]
    pub run: bool,
}

/// Whether `b` is false: an optional group which is not there is not named.
fn is_false(b: &bool) -> bool {
    !*b
}

/// A stored field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResultField {
    /// Field id, unique.
    pub id: String,
    /// Units of the values, `mM`.
    pub units: String,
}

/// A stored tag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResultTag {
    pub name: String,
    /// The dimension of what it tags: `dimension` for cells (`mesh/tags/<name>`, cell indices),
    /// `dimension - 1` for facets (`mesh/facets/<name>`, the vertex indices of each facet).
    #[schemars(range(min = 1, max = 3))]
    pub dim: u32,
}

/// The raster pyramid of the fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RasterMeta {
    /// Pixel size of level 0 in um, must be > 0.
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub um_per_px: f64,
    /// Coordinates in um of the corner of pixel (0, 0) of level 0.
    pub origin_um: [f64; 2],
    /// Number of levels, at least 1.
    #[schemars(range(min = 1))]
    pub levels: u32,
    /// `[rows, cols]` per level, level 0 first.
    pub shapes: Vec<[u64; 2]>,
}

/// The refusal of what was written before the rename: `what` names the version found.
fn pre_voxstrata(what: &str) -> ContractError {
    ContractError::Invalid(format!("{what}: {PRE_VOXSTRATA_REFUSED}"))
}

impl ResultMeta {
    /// The root attributes `value` of a store, read and checked ([`ResultMeta::check`]): the
    /// version first, so that a store of `result/1`, which has no `dimension`, is refused with
    /// what to do rather than with the field it lacks.
    pub fn from_value(value: serde_json::Value) -> Result<ResultMeta, ContractError> {
        match value.get("version").and_then(|v| v.as_str()) {
            Some(RESULT_VERSION_1) => {
                return Err(ContractError::Invalid(RESULT_1_REFUSED.to_string()));
            }
            Some(RESULT_VERSION_2) => return Err(pre_voxstrata(RESULT_VERSION_2)),
            _ => {}
        }
        let meta: ResultMeta = serde_json::from_value(value)
            .map_err(|e| ContractError::Invalid(format!("result attributes: {e}")))?;
        meta.check()?;
        Ok(meta)
    }

    /// Check the rules of the contract; the message names the field.
    pub fn check(&self) -> Result<(), ContractError> {
        let bad = |m: String| Err(ContractError::Invalid(m));
        if self.version == RESULT_VERSION_1 {
            return bad(RESULT_1_REFUSED.to_string());
        }
        if self.version == RESULT_VERSION_2 {
            return Err(pre_voxstrata(RESULT_VERSION_2));
        }
        if self.version != RESULT_VERSION {
            return Err(ContractError::UnsupportedVersion {
                found: self.version.clone(),
                expected: RESULT_VERSION,
            });
        }
        if !(2..=3).contains(&self.dimension) {
            return bad(format!("dimension must be 2 or 3, got {}", self.dimension));
        }
        if self.written > self.times.len() {
            return bad(format!(
                "written ({}) must not exceed the number of times ({})",
                self.written,
                self.times.len()
            ));
        }
        if self.complete && self.written != self.times.len() {
            return bad(format!(
                "complete requires written ({}) to equal the number of times ({})",
                self.written,
                self.times.len()
            ));
        }
        if self
            .times
            .windows(2)
            .any(|w| w[0].partial_cmp(&w[1]) != Some(std::cmp::Ordering::Less))
        {
            return bad("times must be strictly increasing".to_string());
        }
        let mut seen = HashSet::new();
        for f in &self.fields {
            if !seen.insert(f.id.as_str()) {
                return bad(format!("duplicate field id '{}' in fields", f.id));
            }
        }
        let mut names = HashSet::new();
        let d = self.dimension;
        for t in &self.tags {
            if !(d - 1..=d).contains(&t.dim) {
                return bad(format!(
                    "tag '{}': dim must be {} or {d} in a {d}D result, got {}",
                    t.name,
                    d - 1,
                    t.dim
                ));
            }
            if !names.insert(t.name.as_str()) {
                return bad(format!("duplicate tag name '{}' in tags", t.name));
            }
        }
        let mut values = HashSet::new();
        for v in &self.cell_values {
            if !values.insert(v.as_str()) {
                return bad(format!("duplicate name '{v}' in cell_values"));
            }
        }
        if let Some(r) = &self.raster {
            if d != 2 {
                return bad("raster: a 3D result has none (the raster is 2D only)".to_string());
            }
            if r.levels < 1 {
                return bad("raster levels must be >= 1".to_string());
            }
            if r.shapes.len() != r.levels as usize {
                return bad(format!(
                    "raster shapes has {} entries, levels is {}",
                    r.shapes.len(),
                    r.levels
                ));
            }
            if let Some(l) = r.shapes.iter().position(|s| s[0] == 0 || s[1] == 0) {
                return bad(format!("raster shapes of level {l} must be non-zero"));
            }
            if r.um_per_px.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                return bad(format!("raster um_per_px must be > 0, got {}", r.um_per_px));
            }
        }
        if let Some(slide) = &self.slide {
            slide.check()?;
        }
        Ok(())
    }
}

pub fn schema_result() -> serde_json::Value {
    serde_json::to_value(schemars::schema_for!(ResultMeta)).expect("schema is JSON")
}
