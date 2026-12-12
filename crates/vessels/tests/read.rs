//! Reading the vessel tree Arrow files (A, P and V, and B where the set has it) and the terminal
//! table beside them.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, FixedSizeListArray, Float64Array, Int64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::ipc::reader::FileReader;
use arrow::ipc::writer::FileWriter;
use vessels::fixture::{FixtureSchema, write_fixture};
use vessels::{TreeId, UM3_PER_S_PER_L_PER_MIN, VesselError, VesselTrees};

/// An empty directory of its own for one test, under the system temporary directory.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("voxstrata-vessels-{name}-{}", std::process::id()));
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
    // A row of T.arrow is a terminal unit, a terminal of each tree.
    let rows: Vec<usize> = trees
        .terminals
        .iter()
        .map(|terminal| terminal.row)
        .collect();
    assert_eq!(rows, [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]);
}

#[test]
fn a_set_without_a_biliary_tree_reads_its_blood_trees() {
    // B.arrow is optional: a set of the blood alone has the trees A, P and V, and T.arrow's
    // terminals of every tree as it lists them; a missing A, P or V is an error.
    let dir = scratch("without-b");
    write_fixture(&dir, 2, FixtureSchema::Regenerated).unwrap();
    std::fs::remove_file(dir.join("graphs").join("B.arrow")).unwrap();
    let trees = VesselTrees::load(&dir).unwrap();
    let ids: Vec<TreeId> = trees.trees.iter().map(|tree| tree.id).collect();
    assert_eq!(ids, vec![TreeId::A, TreeId::P, TreeId::V]);
    assert_eq!(trees.terminals.len(), 8);

    std::fs::remove_file(dir.join("graphs").join("V.arrow")).unwrap();
    match VesselTrees::load(&dir) {
        Err(VesselError::Io { path, .. }) => assert!(path.ends_with("V.arrow")),
        other => panic!("expected an Io error naming V.arrow, got {other:?}"),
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

/// The real set of 10, whose graphs state the pressures and the flows the generator computed.
fn testdata_set() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/vessels/Rectangle_quad_10")
}

/// Rewrites `coordinates_1` of the Arrow IPC file at `path`, moving every point `shift` mm along
/// x, to make a terminal table whose arterial positions match no node of the arterial tree.
fn move_first_terminal_column(path: &Path, shift: f64) {
    let batches: Vec<RecordBatch> = FileReader::try_new(std::fs::File::open(path).unwrap(), None)
        .unwrap()
        .map(|b| b.unwrap())
        .collect();
    let schema = batches[0].schema();
    let k = schema.index_of("coordinates_1").unwrap();
    let mut out = Vec::new();
    for batch in &batches {
        let list = (batch.column(k).as_any())
            .downcast_ref::<FixedSizeListArray>()
            .unwrap();
        let values = (list.values().as_any())
            .downcast_ref::<Float64Array>()
            .unwrap();
        let moved: Float64Array = (values.iter().enumerate())
            .map(|(i, v)| v.map(|v| if i % 3 == 0 { v + shift } else { v }))
            .collect();
        let field = Arc::new(Field::new_list_field(DataType::Float64, false));
        let moved =
            FixedSizeListArray::try_new(field, 3, Arc::new(moved), list.nulls().cloned()).unwrap();
        let mut columns: Vec<ArrayRef> = batch.columns().to_vec();
        columns[k] = Arc::new(moved);
        out.push(RecordBatch::try_new(schema.clone(), columns).unwrap());
    }
    let mut writer = FileWriter::try_new(std::fs::File::create(path).unwrap(), &schema).unwrap();
    for batch in &out {
        writer.write(batch).unwrap();
    }
    writer.finish().unwrap();
}

#[test]
fn an_inflow_terminal_carries_the_pressure_of_its_node() {
    let set = VesselTrees::load(&testdata_set()).unwrap();
    let found = (set.terminals.iter())
        .find(|t| t.tree == TreeId::A && t.at == [20.0, 10.0, 10.0])
        .expect("the A terminal at [20, 10, 10] mm");
    let pressure = found.pressure_pa.expect("a pressure");
    assert!(
        (pressure - 23.4748 * 133.322_387_415).abs() < 1.0,
        "got {pressure} Pa"
    );
}

#[test]
fn every_terminal_of_the_tissue_carries_a_pressure() {
    // The guard that matters: a position that stopped matching its node would leave every
    // terminal of the tree without the condition a study puts there. All three trees of the
    // tissue state a pressure at their nodes; the biliary one does too, but it has no terminal
    // of the tissue.
    let set = VesselTrees::load(&testdata_set()).unwrap();
    for tree in [TreeId::A, TreeId::P, TreeId::V] {
        let of_tree: Vec<_> = set.terminals.iter().filter(|t| t.tree == tree).collect();
        assert_eq!(of_tree.len(), 11, "{tree:?}");
        assert!(
            (of_tree.iter()).all(|t| t.pressure_pa.is_some_and(f64::is_finite)),
            "{tree:?} has a terminal without a pressure that is a number"
        );
    }
}

#[test]
fn the_pressure_falls_from_the_arterial_terminals_to_the_draining_ones() {
    // The three trees of the tissue state the pressures of one circulation: the arterial
    // terminals are the highest, the portal ones below them, and the draining ones the lowest,
    // which is the gradient a study transports along.
    let set = VesselTrees::load(&testdata_set()).unwrap();
    let mmhg = |tree: TreeId| -> Vec<f64> {
        (set.terminals.iter())
            .filter(|t| t.tree == tree)
            .map(|t| t.pressure_pa.expect("a pressure") / 133.322_387_415)
            .collect()
    };
    let (a, p, v) = (mmhg(TreeId::A), mmhg(TreeId::P), mmhg(TreeId::V));
    assert_eq!((a.len(), p.len(), v.len()), (11, 11, 11));
    let lowest = |values: &[f64]| values.iter().copied().fold(f64::INFINITY, f64::min);
    let highest = |values: &[f64]| values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(lowest(&a) > highest(&p), "A {a:?} against P {p:?}");
    assert!(lowest(&p) > highest(&v), "P {p:?} against V {v:?}");
    assert!(lowest(&v) > 0.0, "V {v:?}");
}

#[test]
fn the_terminal_flows_sum_to_the_flow_of_the_tree() {
    // 0.35 L/min arterial and 1.0 portal, which is the 25/75 split of the 1.35 L/min the liver
    // takes, and the same 1.35 back out through the draining tree. Each tree shares its flow
    // evenly over its terminals.
    let set = VesselTrees::load(&testdata_set()).unwrap();
    for (tree, l_per_min) in [(TreeId::A, 0.35), (TreeId::P, 1.0), (TreeId::V, 1.35)] {
        let total: f64 = (set.terminals.iter())
            .filter(|t| t.tree == tree)
            .map(|t| t.flow_um3_per_s.expect("a flow"))
            .sum();
        let want = l_per_min * 1.0e15 / 60.0;
        assert!(
            (total - want).abs() < 1.0e-3 * want,
            "{tree:?}: {total} um^3/s against {want}"
        );
    }
}

#[test]
fn a_biliary_terminal_has_no_flow() {
    let set = VesselTrees::load(&testdata_set()).unwrap();
    let of_tree: Vec<_> = (set.terminals.iter())
        .filter(|t| t.tree == TreeId::B)
        .collect();
    assert_eq!(of_tree.len(), 11);
    assert!(of_tree.iter().all(|t| t.flow_um3_per_s.is_none()));
}

#[test]
fn a_terminal_away_from_every_node_has_no_pressure() {
    // A terminal the tree's own nodes do not hold takes no neighbour's pressure.
    let dir = scratch("terminal-off-its-node");
    write_fixture(&dir, 3, FixtureSchema::Regenerated).unwrap();
    move_first_terminal_column(&dir.join("graphs/T.arrow"), 1.0);
    let set = VesselTrees::load(&dir).unwrap();
    let of_tree: Vec<_> = (set.terminals.iter())
        .filter(|t| t.tree == TreeId::A)
        .collect();
    assert_eq!(of_tree.len(), 3);
    assert!(of_tree.iter().all(|t| t.pressure_pa.is_none()));
}

#[test]
fn the_fixture_states_a_pressure_for_its_inflow_trees_only() {
    let dir = scratch("fixture-pressures");
    write_fixture(&dir, 3, FixtureSchema::Regenerated).unwrap();
    let set = VesselTrees::load(&dir).unwrap();
    for tree in [TreeId::A, TreeId::P] {
        assert!(
            (set.terminals.iter()).any(|t| t.tree == tree && t.pressure_pa.is_some()),
            "{tree:?}"
        );
    }
    for tree in [TreeId::V, TreeId::B] {
        assert!(
            (set.terminals.iter()).all(|t| t.tree != tree || t.pressure_pa.is_none()),
            "{tree:?}"
        );
    }
}

#[test]
fn the_original_schema_states_the_flows_under_their_short_name() {
    // The older sets name the column `flow_value_1` rather than `flow_value_L_per_min_1`.
    let dir = scratch("original-flows");
    write_fixture(&dir, 3, FixtureSchema::Original).unwrap();
    let set = VesselTrees::load(&dir).unwrap();
    assert!((set.terminals.iter()).any(|t| t.tree == TreeId::A && t.flow_um3_per_s.is_some()));
}

/// Copies the graph files of a set into `dir`, so that a test can rewrite one of them.
fn copy_set(from: &Path, dir: &Path) {
    std::fs::create_dir_all(dir.join("graphs")).unwrap();
    for id in ["A", "P", "V", "B", "T"] {
        let name = format!("graphs/{id}.arrow");
        std::fs::copy(from.join(&name), dir.join(&name)).unwrap();
    }
}

/// Rewrites a `float64` column of the Arrow IPC file at `path` as all NaN, which is what the
/// generator writes in that column past the last node.
fn fill_with_nan(path: &Path, name: &str) {
    let batches: Vec<RecordBatch> = FileReader::try_new(std::fs::File::open(path).unwrap(), None)
        .unwrap()
        .map(|b| b.unwrap())
        .collect();
    let schema = batches[0].schema();
    let k = schema.index_of(name).unwrap();
    let mut out = Vec::new();
    for batch in &batches {
        let mut columns: Vec<ArrayRef> = batch.columns().to_vec();
        columns[k] = Arc::new(Float64Array::from(vec![f64::NAN; batch.num_rows()]));
        out.push(RecordBatch::try_new(schema.clone(), columns).unwrap());
    }
    let mut writer = FileWriter::try_new(std::fs::File::create(path).unwrap(), &schema).unwrap();
    for batch in &out {
        writer.write(batch).unwrap();
    }
    writer.finish().unwrap();
}

#[test]
fn a_pressure_the_file_states_as_nan_is_absent() {
    // The column is padded with NaN past the last node, so a NaN is the file saying nothing. A
    // terminal must then carry no pressure at all, rather than one that is not a number: a NaN
    // reaches `terminals.json` as a null and `terminals.vtu` as a value, and a study would take
    // it for a condition.
    let dir = scratch("nan-pressure");
    copy_set(&testdata_set(), &dir);
    fill_with_nan(&dir.join("graphs/A.arrow"), "nodes_pressures_mmHg");
    let set = VesselTrees::load(&dir).unwrap();

    let of_tree: Vec<_> = (set.terminals.iter())
        .filter(|t| t.tree == TreeId::A)
        .collect();
    assert_eq!(of_tree.len(), 11);
    assert!(
        of_tree.iter().all(|t| t.pressure_pa.is_none()),
        "a NaN reached a terminal as its pressure"
    );
}

/// Rewrites the tree file at `path` with the edge on row `row` of `all_edges` turned around and a
/// `pressure_flows_L_per_min` column of `flows` (padded with NaN to the file's rows).
fn turn_edge_and_add_pressure_flows(path: &Path, row: usize, flows: &[f64]) {
    let batches: Vec<RecordBatch> = FileReader::try_new(std::fs::File::open(path).unwrap(), None)
        .unwrap()
        .map(|b| b.unwrap())
        .collect();
    assert_eq!(batches.len(), 1, "the fixture writes one batch");
    let batch = &batches[0];
    let old = batch.schema();
    let k = old.index_of("all_edges").unwrap();
    let list = (batch.column(k).as_any())
        .downcast_ref::<FixedSizeListArray>()
        .unwrap();
    let mut ids: Vec<i64> = (list.values().as_any())
        .downcast_ref::<Int64Array>()
        .unwrap()
        .values()
        .to_vec();
    ids.swap(2 * row, 2 * row + 1);
    let field = Arc::new(Field::new_list_field(DataType::Int64, false));
    let turned = FixedSizeListArray::try_new(
        field,
        2,
        Arc::new(Int64Array::from(ids)),
        list.nulls().cloned(),
    )
    .unwrap();
    let mut columns: Vec<ArrayRef> = batch.columns().to_vec();
    columns[k] = Arc::new(turned);
    let mut padded = flows.to_vec();
    padded.resize(batch.num_rows(), f64::NAN);
    columns.push(Arc::new(Float64Array::from(padded)));
    let mut fields: Vec<Arc<Field>> = old.fields().iter().cloned().collect();
    fields.push(Arc::new(Field::new(
        "pressure_flows_L_per_min",
        DataType::Float64,
        true,
    )));
    let schema = Arc::new(Schema::new(fields));
    let mut writer = FileWriter::try_new(std::fs::File::create(path).unwrap(), &schema).unwrap();
    writer
        .write(&RecordBatch::try_new(schema.clone(), columns).unwrap())
        .unwrap();
    writer.finish().unwrap();
}

#[test]
fn the_pressure_flow_of_a_terminal_is_into_it_whichever_way_its_edge_is_stored() {
    let dir = scratch("pressure-flow-orientation");
    write_fixture(&dir, 2, FixtureSchema::Regenerated).unwrap();
    // `A.arrow`'s rows: the inlet edge, the hub to terminal 0, the hub to terminal 1, and the
    // self-loops. The edge to terminal 1 is turned around, so its flow from the hub to the
    // terminal is negative along the edge as stored.
    let path = dir.join("graphs").join("A.arrow");
    turn_edge_and_add_pressure_flows(&path, 2, &[0.0, 0.3, -0.2, 0.0, 0.0]);
    let trees = VesselTrees::load(&dir).unwrap();

    let segments = &trees.trees[0].segments;
    assert_eq!(segments[0].a, hub(0), "stored from the hub");
    assert_eq!(segments[1].b, hub(0), "stored towards the hub");
    let flows: Vec<Option<f64>> = (trees.terminals.iter())
        .filter(|terminal| terminal.tree == TreeId::A)
        .map(|terminal| terminal.pressure_flow_um3_per_s)
        .collect();
    assert_eq!(
        flows,
        vec![
            Some(0.3 * UM3_PER_S_PER_L_PER_MIN),
            Some(0.2 * UM3_PER_S_PER_L_PER_MIN),
        ]
    );
    // The other trees state no pressure flows.
    assert!(
        (trees.terminals.iter())
            .filter(|terminal| terminal.tree != TreeId::A)
            .all(|terminal| terminal.pressure_flow_um3_per_s.is_none())
    );
}
