//! A synthetic vessel set written in the shape of the real files, for the tests of this crate and
//! of `mesh`.
//!
//! Each tree is a star: one hub and one terminal per segment, with the four trees spread far
//! enough apart that their terminals do not coincide. `all_edges` carries the same decoration the
//! real files do - one inlet edge whose outer node is not a node of the tree, and one self-loop
//! per terminal - and every column is padded to the longest with nulls, so the fixture exercises
//! the same packed column shape.

use std::path::Path;
use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanArray, FixedSizeListArray, Float64Array, Int64Array, RecordBatch, StringArray,
};
use arrow::buffer::NullBuffer;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::ipc::writer::FileWriter;

use crate::read::{TreeId, VesselError};

/// Which set of column names to write.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FixtureSchema {
    /// The names the sets regenerated in 2026 use: `radius_mm`, `flows_L_per_min`, `volumes_L`.
    Regenerated,
    /// The names the older sets use: `flows`, `volumes`, and no radius at all.
    Original,
}

/// The hub of tree `t`. Its z is the near-zero the generator writes for a coordinate meant to be
/// exactly zero, so reading the fixture also exercises the snap.
fn hub(t: usize) -> [f64; 3] {
    [100.0 * t as f64, 0.0, -1.49e-07]
}

/// Terminal `i` of tree `t`.
fn terminal(t: usize, i: usize) -> [f64; 3] {
    [
        100.0 * t as f64 + 10.0 * (i + 1) as f64,
        20.0 + i as f64,
        3.0 + i as f64,
    ]
}

/// The radius written for segment `i`, in mm.
fn radius_mm(i: usize) -> f64 {
    0.5 + i as f64
}

/// The volume written for segment `i`, in litres.
fn volume_l(i: usize) -> f64 {
    1e-6 * (i as f64 + 1.0)
}

/// Writes a vessel set of four star trees with `segments_per_tree` segments each into
/// `<dir>/graphs/`, creating the directory if it is not there.
pub fn write_fixture(
    dir: &Path,
    segments_per_tree: usize,
    schema: FixtureSchema,
) -> Result<(), VesselError> {
    let graphs = dir.join("graphs");
    std::fs::create_dir_all(&graphs).map_err(|source| VesselError::Io {
        path: graphs.clone(),
        source,
    })?;
    for (t, id) in TreeId::ALL.into_iter().enumerate() {
        let path = graphs.join(format!("{}.arrow", id.letter()));
        write_tree(&path, t, id, segments_per_tree, schema, &radius_mm)?;
    }
    write_terminals(&graphs.join("T.arrow"), segments_per_tree, schema)
}

/// Writes the vessel set of [`write_fixture`] with two segments per tree in the regenerated
/// schema, of which only the first ends at a terminal unit of `T.arrow`: the second ends at a
/// leaf no unit names, of the radius `leaf_radius_mm` (a radius that is no radius stops the
/// trees from being a graph, but not their terminals from being found).
pub fn write_fixture_with_a_leaf(dir: &Path, leaf_radius_mm: f64) -> Result<(), VesselError> {
    let graphs = dir.join("graphs");
    std::fs::create_dir_all(&graphs).map_err(|source| VesselError::Io {
        path: graphs.clone(),
        source,
    })?;
    let radius = |i: usize| if i == 1 { leaf_radius_mm } else { radius_mm(i) };
    let schema = FixtureSchema::Regenerated;
    for (t, id) in TreeId::ALL.into_iter().enumerate() {
        let path = graphs.join(format!("{}.arrow", id.letter()));
        write_tree(&path, t, id, 2, schema, &radius)?;
    }
    write_terminals(&graphs.join("T.arrow"), 1, schema)
}

/// One tree file, segment `i` of the radius `radius(i)` in mm.
fn write_tree(
    path: &Path,
    t: usize,
    id: TreeId,
    n: usize,
    schema: FixtureSchema,
    radius: &dyn Fn(usize) -> f64,
) -> Result<(), VesselError> {
    // The inlet edge, then one edge per segment, then one self-loop per terminal.
    let rows = 2 * n + 1;
    let edge = |i: usize| [0i64, i as i64 + 1];
    let loops = |i: usize| [i as i64 + 1, i as i64 + 1];

    let mut edges = vec![Some([-1i64, 0])];
    edges.extend((0..n).map(|i| Some(edge(i))));
    edges.extend((0..n).map(|i| Some(loops(i))));

    let per_edge = |value: &dyn Fn(usize) -> f64| {
        let mut out = vec![Some(0.0)];
        out.extend((0..n).map(|i| Some(value(i))));
        out.extend((0..n).map(|_| Some(0.0)));
        out
    };

    let mut columns: Vec<(String, ArrayRef)> = vec![
        (
            "vascular_tree_id".to_string(),
            utf8(rows, vec![Some(id.letter().to_string())]),
        ),
        (
            "is_inflow".to_string(),
            boolean(rows, vec![Some(matches!(id, TreeId::A | TreeId::P))]),
        ),
        (
            "nodes_ids".to_string(),
            int64(rows, (0..=n as i64).map(Some).collect()),
        ),
        ("nodes_coordinates".to_string(), {
            let mut nodes = vec![Some(hub(t))];
            nodes.extend((0..n).map(|i| Some(terminal(t, i))));
            points_column(rows, nodes)
        }),
        ("all_edges".to_string(), pairs_column(rows, edges)),
        (
            "terminal_edges".to_string(),
            pairs_column(rows, (0..n).map(|i| Some(edge(i))).collect()),
        ),
        (
            "start_edge".to_string(),
            pairs_column(rows, vec![Some([-1i64, 0])]),
        ),
        (
            "preterminal_edges".to_string(),
            pairs_column(rows, (0..n).map(|i| Some(edge(i))).collect()),
        ),
    ];
    // Only the inflow trees of the real sets state a pressure per node, so only they do here.
    if matches!(id, TreeId::A | TreeId::P) {
        let root_mmhg = if matches!(id, TreeId::A) { 80.0 } else { 10.0 };
        let mut pressures = vec![Some(root_mmhg)];
        pressures.extend((0..n).map(|i| Some(root_mmhg - 0.1 * (i as f64 + 1.0))));
        columns.push(("nodes_pressures_mmHg".to_string(), float64(rows, pressures)));
    }
    match schema {
        FixtureSchema::Regenerated => {
            columns.push(("radius_mm".to_string(), float64(rows, per_edge(radius))));
            columns.push((
                "flows_L_per_min".to_string(),
                float64(rows, per_edge(&|i| 0.1 * (i as f64 + 1.0))),
            ));
            columns.push((
                "volumes_L".to_string(),
                float64(rows, per_edge(&|i| volume_l(i))),
            ));
        }
        FixtureSchema::Original => {
            columns.push((
                "flows".to_string(),
                float64(rows, per_edge(&|i| 0.1 * (i as f64 + 1.0))),
            ));
            columns.push((
                "volumes".to_string(),
                float64(rows, per_edge(&|i| volume_l(i))),
            ));
        }
    }
    write_table(path, columns)
}

/// `T.arrow`: one row per terminal unit, with the four trees' terminals side by side and the
/// three flows of the unit beside them.
fn write_terminals(path: &Path, n: usize, schema: FixtureSchema) -> Result<(), VesselError> {
    let mut columns: Vec<(String, ArrayRef)> = Vec::with_capacity(2 * TreeId::ALL.len());
    for (t, _) in TreeId::ALL.into_iter().enumerate() {
        columns.push((
            format!("coordinates_{}", t + 1),
            points_column(n, (0..n).map(|i| Some(terminal(t, i))).collect()),
        ));
    }
    for (t, id) in TreeId::ALL.into_iter().enumerate() {
        columns.push((
            format!("affiliation_{}", t + 1),
            utf8(n, vec![Some(id.letter().to_string()); n]),
        ));
    }
    // The unit drains through `Outflow`; the two inflows name their tree in the species. The
    // totals are those of the real sets, shared evenly over the terminals.
    for (k, (species, flow_id, total)) in [
        ("T_1", "Outflow", 0.48),
        ("A_3_2", "Q_3_2", 0.096),
        ("P_3_2", "Q_3_2", 0.384),
    ]
    .into_iter()
    .enumerate()
    {
        columns.push((
            format!("species_id_{}", k + 1),
            utf8(n, vec![Some(species.to_string()); n]),
        ));
        columns.push((
            format!("flow_id_{}", k + 1),
            utf8(n, vec![Some(flow_id.to_string()); n]),
        ));
        let name = match schema {
            FixtureSchema::Regenerated => format!("flow_value_L_per_min_{}", k + 1),
            FixtureSchema::Original => format!("flow_value_{}", k + 1),
        };
        columns.push((name, float64(n, vec![Some(total / n as f64); n])));
    }
    write_table(path, columns)
}

/// Writes one Arrow IPC file, every column nullable, in the order given.
fn write_table(path: &Path, columns: Vec<(String, ArrayRef)>) -> Result<(), VesselError> {
    let fields: Vec<Field> = columns
        .iter()
        .map(|(name, array)| Field::new(name, array.data_type().clone(), true))
        .collect();
    let schema = Arc::new(Schema::new(fields));
    let arrays: Vec<ArrayRef> = columns.into_iter().map(|(_, array)| array).collect();
    let batch =
        RecordBatch::try_new(schema.clone(), arrays).map_err(|error| VesselError::Arrow {
            path: path.to_path_buf(),
            message: error.to_string(),
        })?;
    let file = std::fs::File::create(path).map_err(|source| VesselError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut writer = FileWriter::try_new(file, &schema).map_err(|error| VesselError::Arrow {
        path: path.to_path_buf(),
        message: error.to_string(),
    })?;
    writer.write(&batch).map_err(|error| VesselError::Arrow {
        path: path.to_path_buf(),
        message: error.to_string(),
    })?;
    writer.finish().map_err(|error| VesselError::Arrow {
        path: path.to_path_buf(),
        message: error.to_string(),
    })?;
    Ok(())
}

/// Pads a column to `rows` entries with nulls, as the real files do.
fn pad<T>(rows: usize, mut values: Vec<Option<T>>) -> Vec<Option<T>> {
    values.resize_with(rows, || None);
    values
}

fn utf8(rows: usize, values: Vec<Option<String>>) -> ArrayRef {
    Arc::new(StringArray::from_iter(pad(rows, values)))
}

fn boolean(rows: usize, values: Vec<Option<bool>>) -> ArrayRef {
    Arc::new(BooleanArray::from_iter(pad(rows, values)))
}

fn int64(rows: usize, values: Vec<Option<i64>>) -> ArrayRef {
    Arc::new(Int64Array::from_iter(pad(rows, values)))
}

fn float64(rows: usize, values: Vec<Option<f64>>) -> ArrayRef {
    Arc::new(Float64Array::from_iter(pad(rows, values)))
}

fn points_column(rows: usize, values: Vec<Option<[f64; 3]>>) -> ArrayRef {
    let values = pad(rows, values);
    let nulls = NullBuffer::from_iter(values.iter().map(Option::is_some));
    let flat: Vec<f64> = values
        .iter()
        .flat_map(|point| point.unwrap_or([0.0; 3]))
        .collect();
    let field = Arc::new(Field::new_list_field(DataType::Float64, false));
    Arc::new(
        FixedSizeListArray::try_new(field, 3, Arc::new(Float64Array::from(flat)), Some(nulls))
            .expect("the fixture's coordinate lists are well formed"),
    )
}

fn pairs_column(rows: usize, values: Vec<Option<[i64; 2]>>) -> ArrayRef {
    let values = pad(rows, values);
    let nulls = NullBuffer::from_iter(values.iter().map(Option::is_some));
    let flat: Vec<i64> = values
        .iter()
        .flat_map(|pair| pair.unwrap_or([0; 2]))
        .collect();
    let field = Arc::new(Field::new_list_field(DataType::Int64, false));
    Arc::new(
        FixedSizeListArray::try_new(field, 2, Arc::new(Int64Array::from(flat)), Some(nulls))
            .expect("the fixture's edge lists are well formed"),
    )
}
