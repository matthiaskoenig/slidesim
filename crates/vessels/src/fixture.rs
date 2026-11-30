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
        write_tree(&path, t, id, segments_per_tree, schema)?;
    }
    write_terminals(&graphs.join("T.arrow"), segments_per_tree)
}

/// One tree file.
fn write_tree(
    path: &Path,
    t: usize,
    id: TreeId,
    n: usize,
    schema: FixtureSchema,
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
    match schema {
        FixtureSchema::Regenerated => {
            columns.push((
                "radius_mm".to_string(),
                float64(rows, per_edge(&|i| radius_mm(i))),
            ));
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

/// `T.arrow`: one row per terminal unit, with the four trees' terminals side by side.
fn write_terminals(path: &Path, n: usize) -> Result<(), VesselError> {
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
