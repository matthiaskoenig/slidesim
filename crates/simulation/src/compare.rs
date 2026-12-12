//! Two runs compared within a relative tolerance, for the yardstick of changes which may move the
//! numbers by rounding only (`scripts/bench/bitwise_vs.sh` with `RTOL`, the example
//! `compare_runs` of `voxstrata`).
//!
//! - A summary (`summary.json`, as JSON values, [`compare_summaries`]): every number relative to
//!   the largest magnitude, recursively and over both sides, of the element of the outermost
//!   array on its path (for example the whole of `fields.S.mass_balance[2]`: a term of a balance
//!   is measured against the largest term, so the noise of a flux which is zero up to rounding
//!   is no deviation of order 1), or, in no array, of the subtree of its top-level key (all of
//!   `perfusion`); integers, strings, booleans, nulls and the structure (keys, lengths, types)
//!   must match.
//!   What depends on how the run ran is skipped, as the `jq del` of `bitwise_vs.sh`: `phases`,
//!   `threads`, `partition` and `cells.seconds`.
//! - A result (`result.zarr`, [`compare_results`]): the root attributes as a summary (under `meta`,
//!   its keys as top-level keys); the mesh (vertices, cells, element ids, the tags of the cells and
//!   of the facets) and the element ids of the cells exactly; each array of values (the output
//!   times, each field, each cell value, the extents of each, each level of the raster of each
//!   field, the pressure and the velocity of the flow) relative to the largest magnitude in it,
//!   over both sides, with one deviation per array, the largest, at its index. NaN (an output
//!   time not written) must be NaN on both sides. The flow and the vessel trees must be there in
//!   both or in neither, the vessel trees the same exactly; the properties the same names, units,
//!   descriptions and locations, their values compared as the arrays of values; the totals the
//!   same names, each compared as an array of values. The run information (the group `run`:
//!   when, on how many processes and threads, how long) is not compared.
//!
//! A deviation is reported only where the values differ: two identical runs give none.

use serde_json::Value;

#[cfg(not(target_os = "wasi"))]
use crate::ResultData;

/// Where two runs differ.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq)]
pub enum Deviation {
    /// Numbers which differ by `value` relative to their scale (see the module), at `path`;
    /// always finite (a difference which is not, such as one with an infinity, is a mismatch).
    Relative { path: String, value: f64 },
    /// What must match and does not: integers, strings, the structure, the mesh.
    Mismatch { path: String, what: String },
}

/// The paths of a summary which depend on how the run ran, not on its results.
const SKIPPED: [&str; 4] = ["phases", "threads", "partition", "cells.seconds"];

/// The deviations of the summary `b` from the summary `a` (see the module).
#[doc(hidden)]
pub fn compare_summaries(a: &Value, b: &Value) -> Vec<Deviation> {
    let mut out = Vec::new();
    compare_values(a, b, "", Scope::Root, &SKIPPED, &mut out);
    out
}

/// The deviations of the result `b` from the result `a` (see the module).
#[cfg(not(target_os = "wasi"))]
#[doc(hidden)]
pub fn compare_results(a: &ResultData, b: &ResultData) -> Vec<Deviation> {
    let mut out = Vec::new();
    match (serde_json::to_value(&a.meta), serde_json::to_value(&b.meta)) {
        (Ok(x), Ok(y)) => compare_values(&x, &y, "meta", Scope::Root, &[], &mut out),
        _ => out.push(mismatch("meta", "the root attributes are not JSON")),
    }
    let times = |r: &ResultData| r.time.len();
    compare_arrays("time", &a.time, &b.time, &[times(a)], &mut out);
    if a.mesh != b.mesh {
        let size = |r: &ResultData| {
            format!(
                "{}D, {} vertices, {} cells",
                r.mesh.dimension,
                r.mesh.vertex_count(),
                r.mesh.cell_count()
            )
        };
        let what = if size(a) == size(b) {
            format!("the meshes differ ({}, both)", size(a))
        } else {
            format!("{} against {}", size(a), size(b))
        };
        out.push(mismatch("mesh", &what));
    }
    if a.cell_elements != b.cell_elements {
        out.push(mismatch(
            "cells/element",
            &format!(
                "{} elements against {}, or other ids",
                a.cell_elements.len(),
                b.cell_elements.len()
            ),
        ));
    }
    let vertices = a.mesh.vertex_count();
    let elements = a.cell_elements.len();
    for (path, x, y) in pairs("fields", &a.fields, &b.fields, &mut out) {
        compare_arrays(&path, x, y, &[times(a), vertices], &mut out);
    }
    for (path, x, y) in pairs("cells", &a.cells, &b.cells, &mut out) {
        compare_arrays(&path, x, y, &[times(a), elements], &mut out);
    }
    let (x, y) = (&a.extents, &b.extents);
    for (path, x, y) in pairs("extents/fields", &x.fields, &y.fields, &mut out) {
        compare_arrays(&path, x, y, &[times(a), 2], &mut out);
    }
    for (path, x, y) in pairs("extents/cells", &x.cells, &y.cells, &mut out) {
        compare_arrays(&path, x, y, &[times(a), 2], &mut out);
    }
    let shapes = a.meta.raster.as_ref().map(|r| r.shapes.clone());
    for (path, x, y) in pairs("raster", &a.rasters, &b.rasters, &mut out) {
        if x.len() != y.len() {
            let what = format!("{} levels against {}", x.len(), y.len());
            out.push(mismatch(&path, &what));
            continue;
        }
        for (level, (x, y)) in x.iter().zip(y).enumerate() {
            let x: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
            let y: Vec<f64> = y.iter().map(|&v| f64::from(v)).collect();
            let shape = match shapes.as_ref().and_then(|s| s.get(level)) {
                Some(&[rows, cols]) => vec![times(a), rows as usize, cols as usize],
                None => vec![x.len()],
            };
            compare_arrays(&format!("{path}/{level}"), &x, &y, &shape, &mut out);
        }
    }
    match (&a.flow, &b.flow) {
        (Some(x), Some(y)) => {
            let dim = a.mesh.dimension;
            compare_arrays(
                "flow/pressure",
                &x.pressure,
                &y.pressure,
                &[vertices],
                &mut out,
            );
            let shape = [a.mesh.cell_count(), dim];
            compare_arrays("flow/velocity", &x.velocity, &y.velocity, &shape, &mut out);
        }
        (None, None) => {}
        _ => out.push(mismatch("flow", "in one of the results only")),
    }
    let names =
        |r: &ResultData| -> Vec<String> { r.properties.iter().map(|p| p.name.clone()).collect() };
    if names(a) == names(b) {
        for (x, y) in a.properties.iter().zip(&b.properties) {
            let path = format!("properties/{}", x.name);
            if (&x.units, &x.description, x.location) != (&y.units, &y.description, y.location) {
                out.push(mismatch(&path, "other units, description or location"));
            }
            compare_arrays(&path, &x.values, &y.values, &[x.values.len()], &mut out);
        }
    } else {
        let what = format!("{:?} against {:?}", names(a), names(b));
        out.push(mismatch("properties", &what));
    }
    let names =
        |r: &ResultData| -> Vec<String> { r.totals.iter().map(|t| t.name.clone()).collect() };
    if names(a) == names(b) {
        for (x, y) in a.totals.iter().zip(&b.totals) {
            let path = format!("totals/{}", x.name);
            compare_arrays(&path, &x.values, &y.values, &[times(a)], &mut out);
        }
    } else {
        let what = format!("{:?} against {:?}", names(a), names(b));
        out.push(mismatch("totals", &what));
    }
    match (&a.vessels, &b.vessels) {
        (Some(x), Some(y)) if x == y => {}
        (None, None) => {}
        (Some(_), Some(_)) => out.push(mismatch("vessels", "the vessel trees differ")),
        _ => out.push(mismatch("vessels", "in one of the results only")),
    }
    out
}

/// The arrays `a` and `b` of the group `group` paired by name, each with its path
/// `<group>/<name>`; none and a mismatch unless both have the same names in the same order.
#[cfg(not(target_os = "wasi"))]
fn pairs<'a, T>(
    group: &str,
    a: &'a [(String, T)],
    b: &'a [(String, T)],
    out: &mut Vec<Deviation>,
) -> Vec<(String, &'a T, &'a T)> {
    let names = |arrays: &[(String, T)]| -> Vec<String> {
        arrays.iter().map(|(name, _)| name.clone()).collect()
    };
    if names(a) != names(b) {
        let what = format!("the arrays {:?} against {:?}", names(a), names(b));
        out.push(mismatch(group, &what));
        return Vec::new();
    }
    a.iter()
        .zip(b)
        .map(|((name, x), (_, y))| (format!("{group}/{name}"), x, y))
        .collect()
}

/// The largest deviation of the array `b` from `a` relative to the largest magnitude of both, at
/// its index in `shape` (row by row); a mismatch for other lengths, a NaN on one side or a
/// difference which is not finite (an infinity on one side or of both signs).
#[cfg(not(target_os = "wasi"))]
fn compare_arrays(path: &str, a: &[f64], b: &[f64], shape: &[usize], out: &mut Vec<Deviation>) {
    if a.len() != b.len() {
        out.push(mismatch(
            path,
            &format!("{} values against {}", a.len(), b.len()),
        ));
        return;
    }
    let scale = a
        .iter()
        .chain(b)
        .filter(|v| !v.is_nan())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    let mut largest: Option<(usize, f64)> = None;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        if x.is_nan() != y.is_nan() {
            out.push(mismatch(
                &format!("{path}{}", index(i, shape)),
                &format!("{x} against {y}"),
            ));
            return;
        }
        if x.is_nan() || x == y {
            continue;
        }
        let value = (x - y).abs() / scale;
        if !value.is_finite() {
            out.push(mismatch(
                &format!("{path}{}", index(i, shape)),
                &format!("{x} against {y}"),
            ));
            return;
        }
        if largest.is_none_or(|(_, v)| value > v) {
            largest = Some((i, value));
        }
    }
    if let Some((i, value)) = largest {
        out.push(Deviation::Relative {
            path: format!("{path}{}", index(i, shape)),
            value,
        });
    }
}

/// The index `i` of an array of shape `shape`, row by row, as `[t, v]`; plain `[i]` where the
/// shape does not hold it.
#[cfg(not(target_os = "wasi"))]
fn index(i: usize, shape: &[usize]) -> String {
    let total: usize = shape.iter().product();
    if shape.is_empty() || i >= total {
        return format!("[{i}]");
    }
    let mut rest = i;
    let mut indices = vec![0; shape.len()];
    for (k, &n) in shape.iter().enumerate().rev() {
        indices[k] = rest % n;
        rest /= n;
    }
    let indices: Vec<String> = indices.iter().map(usize::to_string).collect();
    format!("[{}]", indices.join(", "))
}

/// Where a number of a summary is: what it is scaled by (see the module).
#[derive(Clone, Copy)]
enum Scope {
    /// The root, above the top-level keys.
    Root,
    /// Under a top-level key and no array: the scale of the subtree of the key.
    Key(f64),
    /// In an element of the outermost array on its path: the scale of the element.
    Element(f64),
}

/// The JSON values `a` and `b` at `path` in `scope`; values under the paths `skipped` are not
/// compared.
fn compare_values(
    a: &Value,
    b: &Value,
    path: &str,
    scope: Scope,
    skipped: &[&str],
    out: &mut Vec<Deviation>,
) {
    if skipped.contains(&path) {
        return;
    }
    // The largest magnitude in `x` and `y`, recursively.
    let largest = |x: &Value, y: &Value| magnitude(x).max(magnitude(y));
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            for (key, value) in x {
                let at = child(path, key);
                match y.get(key) {
                    Some(other) => {
                        let scope = match scope {
                            Scope::Root => Scope::Key(largest(value, other)),
                            scope => scope,
                        };
                        compare_values(value, other, &at, scope, skipped, out);
                    }
                    None if skipped.contains(&at.as_str()) => {}
                    None => out.push(mismatch(&at, "only in the first")),
                }
            }
            for key in y.keys().filter(|key| !x.contains_key(*key)) {
                let at = child(path, key);
                if !skipped.contains(&at.as_str()) {
                    out.push(mismatch(&at, "only in the second"));
                }
            }
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                out.push(mismatch(
                    path,
                    &format!("{} entries against {}", x.len(), y.len()),
                ));
                return;
            }
            for (i, (x, y)) in x.iter().zip(y).enumerate() {
                let scope = match scope {
                    Scope::Root | Scope::Key(_) => Scope::Element(largest(x, y)),
                    scope => scope,
                };
                compare_values(x, y, &format!("{path}[{i}]"), scope, skipped, out);
            }
        }
        (Value::Number(x), Value::Number(y)) => {
            let integer = |n: &serde_json::Number| n.is_i64() || n.is_u64();
            if integer(x) || integer(y) {
                if x != y {
                    out.push(mismatch(path, &format!("{x} against {y}")));
                }
                return;
            }
            let scale = match scope {
                Scope::Key(scale) | Scope::Element(scale) => scale,
                Scope::Root => largest(a, b),
            };
            let (x, y) = (
                x.as_f64().unwrap_or(f64::NAN),
                y.as_f64().unwrap_or(f64::NAN),
            );
            if x != y {
                let value = (x - y).abs() / scale;
                out.push(if value.is_finite() {
                    Deviation::Relative {
                        path: path.to_string(),
                        value,
                    }
                } else {
                    mismatch(path, &format!("{x} against {y}"))
                });
            }
        }
        (x, y) if x == y => {}
        (x, y) => out.push(mismatch(path, &format!("{x} against {y}"))),
    }
}

/// The path of the member `key` of the object at `path`.
fn child(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_string()
    } else {
        format!("{path}.{key}")
    }
}

/// The largest magnitude of the numbers in `value`, recursively; 0 without any.
fn magnitude(value: &Value) -> f64 {
    match value {
        Value::Array(values) => values.iter().map(magnitude).fold(0.0, f64::max),
        Value::Object(values) => values.values().map(magnitude).fold(0.0, f64::max),
        v => v.as_f64().map_or(0.0, f64::abs),
    }
}

fn mismatch(path: &str, what: &str) -> Deviation {
    Deviation::Mismatch {
        path: path.to_string(),
        what: what.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use mesh::CanonicalMesh;
    use serde_json::json;

    use super::*;

    /// A number is relative to the largest magnitude of the element of the outermost array on
    /// its path, here 1.0 (the element `a[0]`), or, in no array, of the subtree of its
    /// top-level key (`b`, 4.0); an equal one gives nothing. A number which is itself the element
    /// is relative to itself.
    #[test]
    fn summary_numbers_are_relative_to_their_group() {
        let a = json!({
            "a": [{"x": 1.0, "y": {"z": 1e-20}}, {"x": 3.0}],
            "b": {"x": 4.0, "y": {"z": 1e-20}},
            "c": [2.0, 4.0],
        });
        let b = json!({
            "a": [{"x": 1.0, "y": {"z": 2e-20}}, {"x": 3.0}],
            "b": {"x": 4.0, "y": {"z": 2e-20}},
            "c": [2.0, 5.0],
        });
        assert_eq!(
            compare_summaries(&a, &b),
            [
                Deviation::Relative {
                    path: "a[0].y.z".to_string(),
                    value: 1e-20
                },
                Deviation::Relative {
                    path: "b.y.z".to_string(),
                    value: 0.25e-20
                },
                Deviation::Relative {
                    path: "c[1]".to_string(),
                    value: 0.2
                },
            ]
        );
    }

    /// The noise of a flux which is zero up to rounding (1e-13 against 4e-13) is measured
    /// against the largest term of its balance (2e4): far below 1e-12.
    #[test]
    fn zero_flux_noise_is_relative_to_its_balance() {
        let balance = |noise: f64| {
            json!({"fields": {"S": {"mass_balance": [{
                "storage_rate": 2.0e4,
                "boundary": {
                    "central_wall": {"advective": -2.0e4, "diffusive": 0.0},
                    "field_cut": {"advective": noise, "diffusive": 0.0},
                },
            }]}}})
        };
        let deviations = compare_summaries(&balance(1e-13), &balance(4e-13));
        let [Deviation::Relative { path, value }] = deviations.as_slice() else {
            panic!("{deviations:?}");
        };
        assert_eq!(
            path,
            "fields.S.mass_balance[0].boundary.field_cut.advective"
        );
        assert!(*value < 1e-12, "{value}");
    }

    /// Integers must be equal, and so must the keys.
    #[test]
    fn summary_integers_and_structure_must_match() {
        let deviations = compare_summaries(&json!({"n": 3}), &json!({"n": 4}));
        assert!(
            matches!(deviations.as_slice(), [Deviation::Mismatch { path, .. }] if path == "n"),
            "{deviations:?}"
        );
        let deviations = compare_summaries(&json!({"n": 3}), &json!({"n": 3, "extra": 1.5}));
        assert!(
            matches!(deviations.as_slice(), [Deviation::Mismatch { path, what }]
                if path == "extra" && what.contains("only in the second")),
            "{deviations:?}"
        );
        let deviations = compare_summaries(&json!({"n": 3, "gone": "x"}), &json!({"n": 3}));
        assert!(
            matches!(deviations.as_slice(), [Deviation::Mismatch { path, .. }] if path == "gone"),
            "{deviations:?}"
        );
    }

    /// What depends on how the run ran is not compared (the `jq del` of `bitwise_vs.sh`).
    #[test]
    fn skipped_keys_are_ignored() {
        let a = json!({
            "phases": {"mesh": 1.0},
            "threads": 1,
            "partition": {"processes": 1},
            "cells": {"seconds": 2.0, "count": 5},
        });
        let b = json!({
            "phases": {"mesh": 3.0, "solve": 1.0},
            "threads": 4,
            "cells": {"seconds": 7.0, "count": 5},
        });
        assert_eq!(compare_summaries(&a, &b), []);
    }

    fn result(u: Vec<f64>, times: usize) -> ResultData {
        let meta = contracts::ResultMeta {
            version: contracts::RESULT_VERSION.to_string(),
            study: "s.study.json".to_string(),
            scene: "s.scene.json".to_string(),
            dimension: 2,
            refinements: 0,
            times: (0..times).map(|t| t as f64).collect(),
            written: times,
            complete: true,
            fields: vec![contracts::ResultField {
                id: "u".to_string(),
                units: "mM".to_string(),
            }],
            cell_values: Vec::new(),
            tags: Vec::new(),
            raster: None,
            slide: None,
            flow: false,
            vessels: false,
            properties: false,
            totals: false,
            run: false,
        };
        let extents = u.chunks(3).flat_map(crate::extent).collect();
        ResultData {
            time: meta.times.clone(),
            meta,
            mesh: CanonicalMesh {
                dimension: 2,
                vertices: vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                cells: vec![0, 1, 2],
                element: vec![0],
                tags: Vec::new(),
            },
            fields: vec![("u".to_string(), u)],
            cell_elements: Vec::new(),
            cells: Vec::new(),
            extents: crate::Extents {
                fields: vec![("u".to_string(), extents)],
                cells: Vec::new(),
            },
            rasters: Vec::new(),
            flow: None,
            vessels: None,
            properties: Vec::new(),
            totals: Vec::new(),
            run: None,
        }
    }

    /// An array is relative to its largest magnitude: 1e-13 against 2.0 is 5e-14; another mesh
    /// or another number of output times is a mismatch.
    #[test]
    fn result_arrays_are_relative_to_their_largest_value() {
        let u = vec![0.5, 1.0, -2.0, 0.25, 0.75, 1.5];
        let mut v = u.clone();
        v[4] += 1e-13;
        let deviations = compare_results(&result(u.clone(), 2), &result(v, 2));
        let [Deviation::Relative { path, value }] = deviations.as_slice() else {
            panic!("{deviations:?}");
        };
        assert_eq!(path, "fields/u[1, 1]");
        assert!((value / 5e-14 - 1.0).abs() < 1e-3, "{value}");
        assert_eq!(
            compare_results(&result(u.clone(), 2), &result(u.clone(), 2)),
            []
        );

        let mut moved = result(u.clone(), 2);
        moved.mesh.vertices[2] = 2.0;
        let deviations = compare_results(&result(u.clone(), 2), &moved);
        assert!(
            deviations
                .iter()
                .any(|d| matches!(d, Deviation::Mismatch { path, .. } if path == "mesh")),
            "{deviations:?}"
        );
        let deviations = compare_results(&result(u, 2), &result(vec![0.0; 9], 3));
        assert!(
            deviations
                .iter()
                .any(|d| matches!(d, Deviation::Mismatch { path, .. } if path == "time")),
            "{deviations:?}"
        );
    }

    /// The flow is compared as values, relative to its largest magnitude; the flow or the vessel
    /// trees in one result only, or other trees, are mismatches.
    #[test]
    fn flow_and_vessels_are_compared() {
        let u = vec![0.5, 1.0, -2.0, 0.25, 0.75, 1.5];
        let with_flow = |dp: f64| {
            let mut r = result(u.clone(), 2);
            r.flow = Some(crate::FlowData {
                pressure: vec![2.0, 1.0 + dp, 0.0],
                velocity: vec![3.0, -1.0],
            });
            r
        };
        assert_eq!(compare_results(&with_flow(0.0), &with_flow(0.0)), []);
        let deviations = compare_results(&with_flow(0.0), &with_flow(2e-13));
        let [Deviation::Relative { path, value }] = deviations.as_slice() else {
            panic!("{deviations:?}");
        };
        assert_eq!(path, "flow/pressure[1]");
        assert!((value / 1e-13 - 1.0).abs() < 1e-3, "{value}");
        let deviations = compare_results(&with_flow(0.0), &result(u.clone(), 2));
        assert!(
            matches!(deviations.as_slice(), [Deviation::Mismatch { path, .. }] if path == "flow"),
            "{deviations:?}"
        );

        let with_trees = |radius: f64| {
            let mut r = result(u.clone(), 2);
            r.vessels = Some(crate::VesselData {
                start: vec![0.0; 3],
                end: vec![1.0; 3],
                radius: vec![radius],
                tree: vec![0],
                trees: vec!["A".to_string()],
            });
            r
        };
        assert_eq!(compare_results(&with_trees(1.0), &with_trees(1.0)), []);
        for other in [with_trees(2.0), result(u.clone(), 2)] {
            let deviations = compare_results(&with_trees(1.0), &other);
            assert!(
                matches!(deviations.as_slice(), [Deviation::Mismatch { path, .. }]
                    if path == "vessels"),
                "{deviations:?}"
            );
        }
    }

    /// The extents are compared as values: relative to their largest magnitude, at `[t, k]`; NaN
    /// (an output time without a finite value) must be NaN on both sides.
    #[test]
    fn extents_are_compared_like_values() {
        let u = vec![0.5, 1.0, -2.0, 0.25, 0.75, 1.5];
        let mut b = result(u.clone(), 2);
        b.extents.fields[0].1[3] += 1e-13;
        let deviations = compare_results(&result(u.clone(), 2), &b);
        let [Deviation::Relative { path, value }] = deviations.as_slice() else {
            panic!("{deviations:?}");
        };
        assert_eq!(path, "extents/fields/u[1, 1]");
        assert!((value / 5e-14 - 1.0).abs() < 1e-3, "{value}");
        let mut b = result(u.clone(), 2);
        b.extents.fields[0].1[0] = f64::NAN;
        let deviations = compare_results(&result(u, 2), &b);
        assert!(
            matches!(deviations.as_slice(), [Deviation::Mismatch { path, .. }]
                if path == "extents/fields/u[0, 0]"),
            "{deviations:?}"
        );
    }

    /// A difference which is not finite fails the comparison: an infinity against a number in an
    /// array (whose scale is then infinite, so the relative difference NaN) or of both signs, and
    /// two numbers of a summary whose difference overflows. Equal infinities do not differ.
    #[test]
    fn non_finite_differences_are_mismatches() {
        // 2 output times of the 3 vertices of the mesh of `result`.
        let u = vec![0.5, 1.0, -2.0, 0.25, 0.75, 1.5];
        for (k, other) in [(1, f64::INFINITY), (5, f64::NEG_INFINITY)] {
            let mut v = u.clone();
            v[k] = other;
            // The extents hold finite values alone: the infinity is a mismatch of the field.
            let deviations = compare_results(&result(u.clone(), 2), &result(v, 2));
            let mismatches: Vec<&Deviation> = (deviations.iter())
                .filter(|d| matches!(d, Deviation::Mismatch { .. }))
                .collect();
            assert!(
                matches!(mismatches.as_slice(), [Deviation::Mismatch { path, what }]
                    if path == &format!("fields/u[{}, {}]", k / 3, k % 3)
                        && what.contains("inf")),
                "{deviations:?}"
            );
        }
        let mut a = u.clone();
        a[3] = f64::INFINITY;
        let mut b = a.clone();
        assert_eq!(
            compare_results(&result(a.clone(), 2), &result(b.clone(), 2)),
            []
        );
        b[3] = f64::NEG_INFINITY;
        let deviations = compare_results(&result(a, 2), &result(b, 2));
        assert!(
            matches!(deviations.as_slice(), [Deviation::Mismatch { path, .. }]
                if path == "fields/u[1, 0]"),
            "{deviations:?}"
        );

        let deviations = compare_summaries(&json!({"x": 1.7e308}), &json!({"x": -1.7e308}));
        assert!(
            matches!(deviations.as_slice(), [Deviation::Mismatch { path, .. }] if path == "x"),
            "{deviations:?}"
        );
    }
}
