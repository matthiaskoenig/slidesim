//! Reading the four vessel tree Arrow files and the terminal table beside them.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::RecordBatch;
use arrow::datatypes::{Field, Schema};
use arrow::ipc::reader::FileReader;
use arrow::ipc::writer::FileWriter;
use vessels::fixture::{FixtureSchema, write_fixture};
use vessels::{TreeId, VesselError, VesselTrees};

/// An empty directory of its own for one test, under the system temporary directory.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("slidesim-vessels-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// The fixture's geometry, mirrored here so the assertions are readable. Tree `t` is a star: one
// hub, and one terminal per segment. The hub sits at z = -1.49e-07, the near-zero the real files
// write, so every segment start also tests the snap.
fn hub(t: usize) -> [f64; 3] {
    [100.0 * t as f64, 0.0, 0.0]
}

fn terminal(t: usize, i: usize) -> [f64; 3] {
    [
        100.0 * t as f64 + 10.0 * (i + 1) as f64,
        20.0 + i as f64,
        3.0 + i as f64,
    ]
}

fn radius_mm(i: usize) -> f64 {
    0.5 + i as f64
}

fn volume_l(i: usize) -> f64 {
    1e-6 * (i as f64 + 1.0)
}

/// Rewrites the Arrow IPC file at `path` without the column `name`, to make a file that is well
/// formed but short of what the reader needs.
fn drop_column(path: &Path, name: &str) {
    let batches: Vec<RecordBatch> = FileReader::try_new(std::fs::File::open(path).unwrap(), None)
        .unwrap()
        .map(|b| b.unwrap())
        .collect();
    let old = batches[0].schema();
    let keep: Vec<usize> = (0..old.fields().len())
        .filter(|&i| old.field(i).name() != name)
        .collect();
    let fields: Vec<Arc<Field>> = keep.iter().map(|&i| old.field(i).clone().into()).collect();
    let schema = Arc::new(Schema::new(fields));
    let mut writer = FileWriter::try_new(std::fs::File::create(path).unwrap(), &schema).unwrap();
    for batch in &batches {
        let columns = keep.iter().map(|&i| batch.column(i).clone()).collect();
        writer
            .write(&RecordBatch::try_new(schema.clone(), columns).unwrap())
            .unwrap();
    }
    writer.finish().unwrap();
}

#[test]
fn reads_a_four_tree_set() {
    let dir = scratch("four-tree-set");
    write_fixture(&dir, 3, FixtureSchema::Regenerated).unwrap();
    let trees = VesselTrees::load(&dir).unwrap();

    let ids: Vec<TreeId> = trees.trees.iter().map(|tree| tree.id).collect();
    assert_eq!(ids, vec![TreeId::A, TreeId::P, TreeId::V, TreeId::B]);
    let inflow: Vec<bool> = trees.trees.iter().map(|tree| tree.is_inflow).collect();
    assert_eq!(inflow, vec![true, true, false, false]);

    for (t, tree) in trees.trees.iter().enumerate() {
        let segments = &tree.segments;
        assert_eq!(segments.len(), 3, "tree {t}");
        for (i, segment) in segments.iter().enumerate() {
            assert_eq!(segment.a, hub(t), "tree {t} segment {i}");
            assert_eq!(segment.b, terminal(t, i), "tree {t} segment {i}");
        }
    }

    assert_eq!(trees.terminals.len(), 12);
    for (t, id) in [TreeId::A, TreeId::P, TreeId::V, TreeId::B]
        .into_iter()
        .enumerate()
    {
        let mine: Vec<[f64; 3]> = trees
            .terminals
            .iter()
            .filter(|terminal| terminal.tree == id)
            .map(|terminal| terminal.at)
            .collect();
        let want: Vec<[f64; 3]> = (0..3).map(|i| terminal(t, i)).collect();
        assert_eq!(mine, want, "terminals of {id:?}");
    }
}

#[test]
fn reads_the_regenerated_column_names() {
    let dir = scratch("regenerated");
    write_fixture(&dir, 2, FixtureSchema::Regenerated).unwrap();
    let trees = VesselTrees::load(&dir).unwrap();

    let segments = &trees.trees[0].segments;
    assert_eq!(segments[0].radius_mm, Some(radius_mm(0)));
    assert_eq!(segments[1].radius_mm, Some(radius_mm(1)));
    assert_eq!(segments[0].volume_l, volume_l(0));
    assert_eq!(segments[1].volume_l, volume_l(1));
}

#[test]
fn reads_the_original_column_names() {
    let dir = scratch("original");
    write_fixture(&dir, 2, FixtureSchema::Original).unwrap();
    let trees = VesselTrees::load(&dir).unwrap();

    let segments = &trees.trees[0].segments;
    assert_eq!(segments[0].radius_mm, None);
    assert_eq!(segments[1].radius_mm, None);
    assert_eq!(segments[0].volume_l, volume_l(0));
    assert_eq!(segments[1].volume_l, volume_l(1));
}

#[test]
fn a_negative_zero_coordinate_is_snapped() {
    let dir = scratch("snap");
    write_fixture(&dir, 1, FixtureSchema::Regenerated).unwrap();
    let trees = VesselTrees::load(&dir).unwrap();

    // The hub is written at z = -1.49e-07, which is a z of exactly 0 in the real files.
    assert_eq!(trees.trees[0].segments[0].a[2], 0.0);
}

#[test]
fn skips_self_loops_and_the_inlet_edge() {
    let dir = scratch("skips");
    write_fixture(&dir, 2, FixtureSchema::Regenerated).unwrap();
    let trees = VesselTrees::load(&dir).unwrap();

    // `all_edges` holds the inlet edge, two real segments and one self-loop per terminal: five
    // edges, of which two are segments.
    let segments = &trees.trees[0].segments;
    assert_eq!(segments.len(), 2);
    assert!(segments.iter().all(|segment| segment.a != segment.b));
}

#[test]
fn reports_a_missing_column_by_name() {
    let dir = scratch("missing-column");
    write_fixture(&dir, 2, FixtureSchema::Regenerated).unwrap();
    drop_column(&dir.join("graphs").join("A.arrow"), "nodes_coordinates");

    match VesselTrees::load(&dir) {
        Err(VesselError::Column { path, column }) => {
            assert!(path.ends_with("A.arrow"), "{}", path.display());
            assert_eq!(column, "nodes_coordinates");
        }
        other => panic!("expected a Column error, got {other:?}"),
    }
}

#[test]
fn reports_the_t_schema_separately() {
    let dir = scratch("t-schema");
    write_fixture(&dir, 2, FixtureSchema::Regenerated).unwrap();
    let graphs = dir.join("graphs");
    std::fs::copy(graphs.join("A.arrow"), graphs.join("T.arrow")).unwrap();

    match VesselTrees::load(&dir) {
        Err(VesselError::Column { path, column }) => {
            assert!(path.ends_with("T.arrow"), "{}", path.display());
            assert_eq!(column, "coordinates_1");
        }
        other => panic!("expected a Column error, got {other:?}"),
    }
}

#[test]
fn the_root_of_a_tree_is_the_inner_node_of_its_start_edge() {
    let dir = scratch("tree-root");
    write_fixture(&dir, 3, FixtureSchema::Regenerated).unwrap();
    let trees = VesselTrees::load(&dir).unwrap();

    for (t, tree) in trees.trees.iter().enumerate() {
        assert_eq!(tree.root, Some(hub(t)), "tree {t}");
    }
}
