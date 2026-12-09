//! Reading a vessel set's five Arrow files.
//!
//! The four tree files are not row-wise tables: every column carries its own number of valid
//! entries and is padded to the longest with nulls, so each column is read by dropping its nulls
//! rather than by walking rows. `T.arrow` is row-wise and has a schema of its own.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use arrow::array::{
    Array, ArrayRef, BooleanArray, FixedSizeListArray, Float64Array, Int64Array, RecordBatch,
    StringArray,
};
use arrow::ipc::reader::FileReader;

/// One litre in cubic millimetres. The vessel files give segment volumes in litres and
/// coordinates in millimetres, so a volume becomes a length cubed by multiplying with this.
pub const VOLUME_UNIT_MM3: f64 = 1e6;

/// One millimetre of mercury in pascals. The tree files state node pressures in mmHg.
pub const PA_PER_MMHG: f64 = 133.322_387_415;

/// One litre per minute in cubic micrometres per second. `T.arrow` states terminal flows in
/// litres per minute.
pub const UM3_PER_S_PER_L_PER_MIN: f64 = 1e15 / 60.0;

/// How near zero a coordinate has to be, in mm, to be read as exactly zero. The generator writes
/// values such as `-1.49e-07` for a coordinate meant to sit on the box face at zero, and a
/// terminal must not fall outside the domain over a rounding error.
const SNAP_MM: f64 = 1e-6;

/// Which of the four trees a segment or a terminal belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum TreeId {
    /// Arterial, an inflow tree.
    A,
    /// Portal, an inflow tree.
    P,
    /// Hepatic vein, the draining tree.
    V,
    /// Biliary, closed: it only excludes volume.
    B,
}

impl TreeId {
    /// The four trees, in the order [`VesselTrees::load`] reads them.
    pub const ALL: [TreeId; 4] = [TreeId::A, TreeId::P, TreeId::V, TreeId::B];

    /// The letter that names the tree's file and its `affiliation` entries in `T.arrow`.
    pub fn letter(self) -> &'static str {
        match self {
            TreeId::A => "A",
            TreeId::P => "P",
            TreeId::V => "V",
            TreeId::B => "B",
        }
    }

    /// The tree a letter names, or `None` for anything else.
    pub fn from_letter(letter: &str) -> Option<TreeId> {
        TreeId::ALL.into_iter().find(|id| id.letter() == letter)
    }
}

/// One tree of a vessel set: its segments, which way it flows, and where it meets the rest of
/// the circulation.
#[derive(Clone, PartialEq, Debug)]
pub struct RawTree {
    /// Which tree this is.
    pub id: TreeId,
    /// Whether the tree carries blood into the tissue (`A` and `P`) or out of it (`V` and `B`).
    pub is_inflow: bool,
    /// Where the tree meets the rest of the circulation, in mm: the endpoint of `start_edge`
    /// which is a node of the tree. The other endpoint is not a node of it, which is what marks
    /// that edge as the inlet rather than a vessel. `None` where `start_edge` names no node of
    /// the tree, which leaves the tree without a root and so without a direction.
    pub root: Option<[f64; 3]>,
    /// The tree's vessels, each between two of its nodes.
    pub segments: Vec<RawSegment>,
}

/// One vessel segment, as the file gives it: the two node positions it runs between, in mm, and
/// its volume in litres. `radius_mm` is present only in the sets that carry a `radius_mm` column;
/// for the others the radius is derived from the volume and the length.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct RawSegment {
    /// The position of the segment's first node, in mm.
    pub a: [f64; 3],
    /// The position of the segment's second node, in mm.
    pub b: [f64; 3],
    /// The segment's lumen volume, in litres.
    pub volume_l: f64,
    /// The segment's radius in mm, when the file states one.
    pub radius_mm: Option<f64>,
}

/// One terminal of one tree, where that tree exchanges with the tissue.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct RawTerminal {
    /// The tree the terminal belongs to.
    pub tree: TreeId,
    /// The row of `T.arrow` that lists the terminal, its terminal unit (from 0): the terminals
    /// of the trees of one unit share it.
    pub row: usize,
    /// The terminal's position, in mm.
    pub at: [f64; 3],
    /// The pressure in Pa of the node of its tree the terminal sits on, where that tree's graph
    /// states one. A terminal whose position is no node of its tree has none, and so has one whose
    /// tree carries no pressure column or leaves that node's entry as NaN.
    pub pressure_pa: Option<f64>,
    /// The flow in um^3/s through the terminal, as `T.arrow` states it. The biliary terminal of a
    /// unit has none.
    ///
    /// These are the generator's design flows (in the sets of 2026 an equal flow per terminal of
    /// a tree), not the flows its stored node pressures drive: those are
    /// [`RawTerminal::pressure_flow_um3_per_s`].
    pub flow_um3_per_s: Option<f64>,
    /// The flow in um^3/s through the segment ending at the terminal in the generator's own
    /// pressure solution, the tree file's `pressure_flows_L_per_min`: the flow its node
    /// pressures (`nodes_pressures_mmHg`, [`RawTerminal::pressure_pa`]) drive through its
    /// conductances, which conserves mass at every node. Positive where it flows along the tree
    /// into the terminal (an inflow tree's terminal feeding its unit), negative where it flows
    /// out of the terminal into the tree (a draining tree's): the file states it along the
    /// segment's own orientation in `all_edges`, which the reader turns to the terminal's. `None`
    /// where the tree file has no such column, or the terminal's position is no leaf of its tree.
    pub pressure_flow_um3_per_s: Option<f64>,
}

/// The key a node position is looked up by: its bits, so that a terminal of `T.arrow` matches the
/// node of its tree holding exactly the same position. Both tables are read through
/// [`points`], so both are snapped the same way before they are compared.
pub(crate) fn node_key(at: [f64; 3]) -> [u64; 3] {
    at.map(f64::to_bits)
}

/// A whole vessel set: its trees with their segments, and every tree's terminals.
#[derive(Clone, Debug)]
pub struct VesselTrees {
    /// The trees in the order of [`TreeId::ALL`]: A, P and V, and B where the set has
    /// `B.arrow` ([`VesselTrees::load`]).
    pub trees: Vec<RawTree>,
    /// Every terminal of every tree, as `T.arrow` lists them.
    pub terminals: Vec<RawTerminal>,
    /// The pressure in Pa at each node of each tree, by the node's position in mm, for the trees
    /// whose graph states one. A tree that carries no pressure column has no node here, and
    /// neither has a node the column leaves as NaN.
    pub node_pressures_pa: HashMap<(TreeId, [u64; 3]), f64>,
}

/// What can go wrong reading a vessel set.
#[derive(Debug, thiserror::Error)]
pub enum VesselError {
    /// A file could not be opened or written.
    #[error("{path}: {source}")]
    Io {
        /// The file.
        path: PathBuf,
        /// The underlying error.
        source: std::io::Error,
    },
    /// A file is not a well formed Arrow IPC file, or its contents do not fit together.
    #[error("{path}: {message}")]
    Arrow {
        /// The file.
        path: PathBuf,
        /// What is wrong.
        message: String,
    },
    /// A file does not have a column the reader needs.
    #[error("{path}: no column {column}")]
    Column {
        /// The file.
        path: PathBuf,
        /// The column that is missing, or that has the wrong type.
        column: String,
    },
    /// The geometry of a vessel set does not make sense.
    #[error("{message}")]
    Geometry {
        /// What is wrong.
        message: String,
    },
    /// A file holds no rows at all.
    #[error("{path}: no rows")]
    Empty {
        /// The file.
        path: PathBuf,
    },
}

impl VesselTrees {
    /// Reads `<dir>/graphs/{A,P,V}.arrow`, `<dir>/graphs/B.arrow` where the set has it, and
    /// `<dir>/graphs/T.arrow`. A set without `B.arrow` is one of the blood alone: it has no tree
    /// B, and its terminals of B are those `T.arrow` lists.
    pub fn load(dir: &Path) -> Result<VesselTrees, VesselError> {
        let graphs = dir.join("graphs");
        let mut trees = Vec::with_capacity(TreeId::ALL.len());
        let mut pressures = HashMap::with_capacity(TreeId::ALL.len());
        let mut leaf_flows = HashMap::with_capacity(TreeId::ALL.len());
        for id in TreeId::ALL {
            let path = graphs.join(format!("{}.arrow", id.letter()));
            if id == TreeId::B && !path.exists() {
                continue;
            }
            let batches = read_batches(&path)?;
            let (tree, of_tree, of_leaves) = read_tree(id, &path, &batches)?;
            trees.push(tree);
            pressures.insert(id, of_tree);
            leaf_flows.insert(id, of_leaves);
        }
        let path = graphs.join("T.arrow");
        let batches = read_batches(&path)?;
        let terminals = read_terminals(&path, &batches, &pressures, &leaf_flows)?;
        // Kept beyond the terminals: the walls carry the same pressures to the file a viewer
        // draws the trees from, which is where the gradient down a tree can be seen at all.
        let node_pressures_pa = (pressures.iter())
            .flat_map(|(&id, of_tree)| of_tree.iter().map(move |(&at, &pa)| ((id, at), pa)))
            .collect();
        Ok(VesselTrees {
            trees,
            terminals,
            node_pressures_pa,
        })
    }
}

/// Every record batch of one Arrow IPC file.
fn read_batches(path: &Path) -> Result<Vec<RecordBatch>, VesselError> {
    let file = std::fs::File::open(path).map_err(|source| VesselError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let reader = FileReader::try_new(file, None).map_err(|error| arrow_error(path, error))?;
    let mut batches = Vec::new();
    for batch in reader {
        batches.push(batch.map_err(|error| arrow_error(path, error))?);
    }
    if batches.iter().all(|batch| batch.num_rows() == 0) {
        return Err(VesselError::Empty {
            path: path.to_path_buf(),
        });
    }
    Ok(batches)
}

/// What [`read_tree`] reads from one tree file: the tree, the pressure in Pa of each node by
/// position, and the pressure solution's flow in um^3/s into each leaf by position.
type TreeRead = (RawTree, HashMap<[u64; 3], f64>, HashMap<[u64; 3], f64>);

/// One tree file: its inflow flag and the segments of `all_edges` that are real vessels, with
/// the pressure in Pa of each of its nodes beside it, which only the inflow trees state, and the
/// flow in um^3/s of the pressure solution (`pressure_flows_L_per_min`) through the one segment
/// at each leaf, where the file has that column, positive into the leaf.
///
/// A column shorter than `all_edges` (`volumes`, `radius_mm`, `pressure_flows_L_per_min`) or
/// than the nodes (`nodes_pressures_mmHg`) is an error: the real files pad every column to the
/// longest, so a short one is a corrupt file, not a set that leaves values out.
fn read_tree(id: TreeId, path: &Path, batches: &[RecordBatch]) -> Result<TreeRead, VesselError> {
    let is_inflow = first_bool(&require(batches, "is_inflow", path)?, "is_inflow", path)?;
    let node_ids = ints(&require(batches, "nodes_ids", path)?, "nodes_ids", path)?;
    let nodes = points(
        &require(batches, "nodes_coordinates", path)?,
        "nodes_coordinates",
        path,
    )?;
    let edges = pairs(&require(batches, "all_edges", path)?, "all_edges", path)?;
    let start = pairs(&require(batches, "start_edge", path)?, "start_edge", path)?;

    // The sets regenerated in 2026 name the units in the column; the older ones do not. Both
    // shapes are read, and only the volume is required: a radius the file does not state is
    // derived from the volume later.
    let volumes = match column(batches, "volumes_L") {
        Some(arrays) => floats(&arrays, "volumes_L", path)?,
        None => match column(batches, "volumes") {
            Some(arrays) => floats(&arrays, "volumes", path)?,
            None => {
                return Err(VesselError::Column {
                    path: path.to_path_buf(),
                    column: "volumes_L".to_string(),
                });
            }
        },
    };
    let radii = match column(batches, "radius_mm") {
        Some(arrays) => Some(floats(&arrays, "radius_mm", path)?),
        None => None,
    };
    let pressure_flows = match column(batches, "pressure_flows_L_per_min") {
        Some(arrays) => Some(floats(&arrays, "pressure_flows_L_per_min", path)?),
        None => None,
    };
    // Only `A` and `P` carry pressures; `V` and `B` have no such column at all. The column holds
    // one value per row of the file rather than one per node, and the nodes come first, so the
    // first `nodes.len()` of them are the nodes' own.
    let pressures: HashMap<[u64; 3], f64> = match column(batches, "nodes_pressures_mmHg") {
        Some(arrays) => {
            let values = floats(&arrays, "nodes_pressures_mmHg", path)?;
            if values.len() < nodes.len() {
                return Err(mismatch(
                    path,
                    "nodes_pressures_mmHg",
                    values.len(),
                    nodes.len(),
                ));
            }
            // Past the last node the column is padded with NaN, and a NaN is the file saying
            // nothing: it must not reach a terminal as a pressure that is not a number.
            (nodes.iter().zip(&values))
                .filter(|&(_, &mmhg)| mmhg.is_finite())
                .map(|(&at, &mmhg)| (node_key(at), mmhg * PA_PER_MMHG))
                .collect()
        }
        None => HashMap::new(),
    };

    if node_ids.len() != nodes.len() {
        return Err(mismatch(
            path,
            "nodes_coordinates",
            nodes.len(),
            node_ids.len(),
        ));
    }
    if volumes.len() < edges.len() {
        return Err(mismatch(path, "volumes", volumes.len(), edges.len()));
    }
    if let Some(radii) = &radii
        && radii.len() < edges.len()
    {
        return Err(mismatch(path, "radius_mm", radii.len(), edges.len()));
    }
    if let Some(flows) = &pressure_flows
        && flows.len() < edges.len()
    {
        return Err(mismatch(
            path,
            "pressure_flows_L_per_min",
            flows.len(),
            edges.len(),
        ));
    }

    let index: HashMap<i64, usize> = node_ids.iter().copied().zip(0..).collect();
    let mut segments = Vec::with_capacity(edges.len());
    let mut degree: HashMap<usize, usize> = HashMap::new();
    // The pressure solution's flow of each segment, by its two nodes.
    let mut segment_flows = Vec::new();
    for (i, edge) in edges.iter().enumerate() {
        // `all_edges` carries one self-loop per terminal and one inlet edge whose outer node is
        // not a node of the tree. Neither is a vessel.
        if edge[0] == edge[1] {
            continue;
        }
        let (Some(&a), Some(&b)) = (index.get(&edge[0]), index.get(&edge[1])) else {
            continue;
        };
        *degree.entry(a).or_default() += 1;
        *degree.entry(b).or_default() += 1;
        if let Some(flows) = &pressure_flows {
            segment_flows.push((a, b, flows[i] * UM3_PER_S_PER_L_PER_MIN));
        }
        segments.push(RawSegment {
            a: nodes[a],
            b: nodes[b],
            volume_l: volumes[i],
            radius_mm: radii.as_ref().map(|radii| radii[i]),
        });
    }

    // `start_edge` names the vessel where the tree meets the rest of the circulation. Its outer
    // end is the root: the one leaf of the tree which exchanges with nothing, and the node every
    // other one is reached from. Of its two nodes that is the one of the lower degree, which is
    // the leaf against the bifurcation at the other end; a set whose start edge names only one
    // node of the tree, as the test fixture's does, leaves that node.
    let root = (start.iter().flatten())
        .filter_map(|id| index.get(id).copied())
        .filter(|i| degree.contains_key(i))
        .min_by_key(|i| degree[i])
        .map(|i| nodes[i]);
    // The file's flow runs from `a` to `b`: into `b`, out of `a`.
    let leaf_flows = (segment_flows.iter())
        .flat_map(|&(a, b, flow)| [(a, -flow), (b, flow)])
        .filter(|&(node, _)| degree[&node] == 1)
        .map(|(node, flow)| (node_key(nodes[node]), flow))
        .collect();
    Ok((
        RawTree {
            id,
            is_inflow,
            root,
            segments,
        },
        pressures,
        leaf_flows,
    ))
}

/// `T.arrow`: four coordinate columns and four affiliation columns, one terminal unit per row,
/// with three flows beside them. `pressures` holds each tree's nodes by position, `leaf_flows`
/// the pressure solution's flow of the segment at each of its leaves by position.
fn read_terminals(
    path: &Path,
    batches: &[RecordBatch],
    pressures: &HashMap<TreeId, HashMap<[u64; 3], f64>>,
    leaf_flows: &HashMap<TreeId, HashMap<[u64; 3], f64>>,
) -> Result<Vec<RawTerminal>, VesselError> {
    let mut columns = Vec::with_capacity(TreeId::ALL.len());
    for k in 1..=TreeId::ALL.len() {
        let coordinates = format!("coordinates_{k}");
        let at = points(&require(batches, &coordinates, path)?, &coordinates, path)?;
        let affiliation = format!("affiliation_{k}");
        let trees = strings(&require(batches, &affiliation, path)?, &affiliation, path)?;
        if trees.len() != at.len() {
            return Err(mismatch(path, &affiliation, trees.len(), at.len()));
        }
        columns.push((at, trees));
    }

    let rows = columns[0].0.len();
    let flows = read_flows(path, batches, rows)?;
    let mut terminals = Vec::with_capacity(rows * columns.len());
    for row in 0..rows {
        for (k, (at, trees)) in columns.iter().enumerate() {
            if at.len() != rows {
                return Err(mismatch(
                    path,
                    &format!("coordinates_{}", k + 1),
                    at.len(),
                    rows,
                ));
            }
            let tree = TreeId::from_letter(&trees[row]).ok_or_else(|| VesselError::Arrow {
                path: path.to_path_buf(),
                message: format!(
                    "affiliation_{} row {row} is {:?}, not one of A, P, V, B",
                    k + 1,
                    trees[row]
                ),
            })?;
            terminals.push(RawTerminal {
                tree,
                row,
                at: at[row],
                pressure_pa: (pressures.get(&tree))
                    .and_then(|of_tree| of_tree.get(&node_key(at[row])))
                    .copied(),
                flow_um3_per_s: flows[row].get(&tree).copied(),
                pressure_flow_um3_per_s: (leaf_flows.get(&tree))
                    .and_then(|of_tree| of_tree.get(&node_key(at[row])))
                    .copied(),
            });
        }
    }
    Ok(terminals)
}

/// The three flows of each row of `T.arrow`, in um^3/s, by the tree each belongs to.
///
/// Which flow belongs to which tree is read from the row rather than assumed from the column
/// number: the one whose `flow_id` is `Outflow` drains the unit, and the others are named after
/// their species. A set that states no flows at all leaves every row empty.
fn read_flows(
    path: &Path,
    batches: &[RecordBatch],
    rows: usize,
) -> Result<Vec<HashMap<TreeId, f64>>, VesselError> {
    let mut flows = vec![HashMap::new(); rows];
    for k in 1..=3 {
        // The sets regenerated in 2026 name the units in the column; the older ones do not.
        let long = format!("flow_value_L_per_min_{k}");
        let short = format!("flow_value_{k}");
        let (values, name) = match column(batches, &long) {
            Some(arrays) => (floats(&arrays, &long, path)?, long),
            None => match column(batches, &short) {
                Some(arrays) => (floats(&arrays, &short, path)?, short),
                None => continue,
            },
        };
        let species_name = format!("species_id_{k}");
        let flow_name = format!("flow_id_{k}");
        let species = strings(&require(batches, &species_name, path)?, &species_name, path)?;
        let ids = strings(&require(batches, &flow_name, path)?, &flow_name, path)?;
        for (column, length) in [
            (&name, values.len()),
            (&species_name, species.len()),
            (&flow_name, ids.len()),
        ] {
            if length < rows {
                return Err(mismatch(path, column, length, rows));
            }
        }
        for (row, flow) in flows.iter_mut().enumerate() {
            // `Outflow` is the unit draining into the venous tree; the inflows name their tree in
            // the species, as `A_3_2` does.
            let tree = if ids[row] == "Outflow" {
                Some(TreeId::V)
            } else {
                species[row].split('_').next().and_then(TreeId::from_letter)
            };
            if let Some(tree) = tree {
                flow.insert(tree, values[row] * UM3_PER_S_PER_L_PER_MIN);
            }
        }
    }
    Ok(flows)
}

/// The arrays of one column across every batch, or `None` when the column is not there.
fn column<'a>(batches: &'a [RecordBatch], name: &str) -> Option<Vec<&'a ArrayRef>> {
    batches
        .iter()
        .map(|batch| batch.column_by_name(name))
        .collect()
}

/// The arrays of one column the reader cannot do without.
fn require<'a>(
    batches: &'a [RecordBatch],
    name: &str,
    path: &Path,
) -> Result<Vec<&'a ArrayRef>, VesselError> {
    column(batches, name).ok_or_else(|| VesselError::Column {
        path: path.to_path_buf(),
        column: name.to_string(),
    })
}

/// Every valid entry of a `double` column.
fn floats(arrays: &[&ArrayRef], name: &str, path: &Path) -> Result<Vec<f64>, VesselError> {
    let mut out = Vec::new();
    for array in arrays {
        let array = downcast::<Float64Array>(array, name, path)?;
        out.extend(
            (0..array.len())
                .filter(|&i| array.is_valid(i))
                .map(|i| array.value(i)),
        );
    }
    Ok(out)
}

/// Every valid entry of an `int64` column.
fn ints(arrays: &[&ArrayRef], name: &str, path: &Path) -> Result<Vec<i64>, VesselError> {
    let mut out = Vec::new();
    for array in arrays {
        let array = downcast::<Int64Array>(array, name, path)?;
        out.extend(
            (0..array.len())
                .filter(|&i| array.is_valid(i))
                .map(|i| array.value(i)),
        );
    }
    Ok(out)
}

/// Every valid entry of a `string` column.
fn strings(arrays: &[&ArrayRef], name: &str, path: &Path) -> Result<Vec<String>, VesselError> {
    let mut out = Vec::new();
    for array in arrays {
        let array = downcast::<StringArray>(array, name, path)?;
        out.extend(
            (0..array.len())
                .filter(|&i| array.is_valid(i))
                .map(|i| array.value(i).to_string()),
        );
    }
    Ok(out)
}

/// The first valid entry of a `bool` column, such as `is_inflow`, which has exactly one.
fn first_bool(arrays: &[&ArrayRef], name: &str, path: &Path) -> Result<bool, VesselError> {
    for array in arrays {
        let array = downcast::<BooleanArray>(array, name, path)?;
        if let Some(i) = (0..array.len()).find(|&i| array.is_valid(i)) {
            return Ok(array.value(i));
        }
    }
    Err(VesselError::Arrow {
        path: path.to_path_buf(),
        message: format!("{name} has no value"),
    })
}

/// Every valid entry of a `fixed_size_list<double>[3]` column, snapped onto zero near zero.
fn points(arrays: &[&ArrayRef], name: &str, path: &Path) -> Result<Vec<[f64; 3]>, VesselError> {
    let mut out = Vec::new();
    for array in arrays {
        let list = fixed_size_list(array, 3, name, path)?;
        for i in 0..list.len() {
            if !list.is_valid(i) {
                continue;
            }
            let row = list.value(i);
            let row = downcast::<Float64Array>(&row, name, path)?;
            out.push([snap(row.value(0)), snap(row.value(1)), snap(row.value(2))]);
        }
    }
    Ok(out)
}

/// Every valid entry of a `fixed_size_list<int64>[2]` column.
fn pairs(arrays: &[&ArrayRef], name: &str, path: &Path) -> Result<Vec<[i64; 2]>, VesselError> {
    let mut out = Vec::new();
    for array in arrays {
        let list = fixed_size_list(array, 2, name, path)?;
        for i in 0..list.len() {
            if !list.is_valid(i) {
                continue;
            }
            let row = list.value(i);
            let row = downcast::<Int64Array>(&row, name, path)?;
            out.push([row.value(0), row.value(1)]);
        }
    }
    Ok(out)
}

/// A column as a fixed size list of the expected width.
fn fixed_size_list<'a>(
    array: &'a ArrayRef,
    width: i32,
    name: &str,
    path: &Path,
) -> Result<&'a FixedSizeListArray, VesselError> {
    let list = downcast::<FixedSizeListArray>(array, name, path)?;
    if list.value_length() != width {
        return Err(VesselError::Column {
            path: path.to_path_buf(),
            column: name.to_string(),
        });
    }
    Ok(list)
}

/// A column as the array type the reader expects, or a [`VesselError::Column`] naming it.
fn downcast<'a, T: 'static>(
    array: &'a ArrayRef,
    name: &str,
    path: &Path,
) -> Result<&'a T, VesselError> {
    array
        .as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| VesselError::Column {
            path: path.to_path_buf(),
            column: name.to_string(),
        })
}

/// A coordinate, with anything within [`SNAP_MM`] of zero read as exactly zero.
fn snap(x: f64) -> f64 {
    if x.abs() <= SNAP_MM { 0.0 } else { x }
}

fn arrow_error(path: &Path, error: arrow::error::ArrowError) -> VesselError {
    VesselError::Arrow {
        path: path.to_path_buf(),
        message: error.to_string(),
    }
}

fn mismatch(path: &Path, name: &str, got: usize, want: usize) -> VesselError {
    VesselError::Arrow {
        path: path.to_path_buf(),
        message: format!("{name} has {got} values where {want} are needed"),
    }
}
