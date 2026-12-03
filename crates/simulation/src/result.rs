//! `result/2`: the store `<out>/result.zarr` of a run, mesh native ([`ResultWriter`]), and its
//! reader ([`read_result`]), of a 2D or a 3D mesh.
//!
//! The store is the Zarr v3 group of the contract `result/2` (see `contracts::ResultMeta` and
//! `docs/contracts.md`): the canonical finest mesh ([`mesh::Mesh::canonical`]: `mesh/vertices`,
//! `mesh/cells`, `mesh/element`, `mesh/tags/<name>`, `mesh/facets/<name>`), the output times
//! (`time`), every field at the canonical vertices per output time (`fields/<id>`, one chunk
//! `[1, V]` per time) and, with cells, the element ids of the cells (`cells/element`, ascending)
//! and each cell value per output time (`cells/<value>`, one chunk `[1, C]` per time), and the
//! range of every field and cell value per output time (`extents/fields/<id>`,
//! `extents/cells/<value>`, one chunk `[T, 2]` for all times, rewritten whole at each output
//! time), zstd compressed. The root attributes are the [`ResultMeta`]; they name each of the
//! optional groups `flow`, `vessels`, `properties`, `totals` and `run` the store has (`"flow":
//! true`, ...), so that a reader never asks for one which is not there.
//!
//! Two groups hold what does not change with time, each written once when the store is made and
//! absent when the run has none of it ([`FlowData`], [`VesselData`]):
//!
//! - `flow`, the steady Darcy perfusion of a study with `perfusion`: `flow/pressure` (Pa) at the
//!   canonical vertices, `[V]`, and `flow/velocity` (um/s), the mean of the conservative velocity
//!   over each canonical cell ([`pde::Flow::cell_velocity`]), `[N, dim]`.
//! - `vessels`, the vessel trees of a scene of the format `vessels` whose mesh the run generated:
//!   every segment of every tree, also those beyond the block and those the radius cutoff left in
//!   place, as `vessels/start` and `vessels/end` (um, `[n, 3]`), `vessels/radius` (um, `[n]`) and
//!   `vessels/tree` (u8, `[n]`), the index of its tree in the attribute `trees` of the group
//!   `vessels`, the letters of the trees which have segments (`A`, `P`, `V`, `B`) in the order
//!   of their first segment.
//!
//! Each array of `flow` and `vessels` but `vessels/tree` has the attribute `units`.
//!
//! The group `properties` holds the fixed properties per canonical cell or vertex
//! ([`Property`], see [`crate::properties`]), `properties/<name>` (f64, `[N]` or `[V]`) with the
//! attributes `units`, `description` and `location` (`cell` or `point`); the attribute `names` of
//! the group lists them in order, since a reader over HTTP cannot list a group. Every store has
//! it (`mesh.volume` is always there).
//!
//! The group `totals` holds the time courses of the summary ([`Total`], see [`crate::totals`]),
//! `totals/<name>` (f64, `[T]`, one chunk) with the attributes `units` and `description`, the
//! attribute `names` of the group listing them. Every store has it. Each is written whole at each
//! output time, as the extents are (encoded in the scratch directory, renamed over the chunk),
//! NaN for the output times not reached; a name which appears later (the tags of the balances,
//! with the first interval) gets its array then, and the names, the `zarr.json` of the group,
//! are replaced by a rename after the arrays.
//!
//! The group `run` has no arrays: its attributes are the information of the run
//! ([`contracts::RunInfo`], [`Simulation::run_info`]), written when the store is made and again
//! by [`ResultWriter::finish`] after the end, each time by a rename. It names no directory of the
//! machine, no user and no host.
//!
//! - `study` and `scene` are the file names of the study and its scene (the last component of
//!   their paths, without directories): the store names no path of the machine it was written
//!   on. The study's path is an argument of [`ResultWriter::create`] (a [`Simulation`] holds the
//!   study, not the file it was read from).
//! - A tag of the cells (of the dimension of the mesh) is `mesh/tags/<name>` of shape `[k]`, the
//!   indices of its cells ascending; a tag of the facets (one dimension lower) is
//!   `mesh/facets/<name>` of shape `[k, dim]`, each facet its vertex indices ascending, the
//!   facets ascending. A tag of a lower dimension (points; edges in 3D) is not written, in
//!   neither the arrays nor `tags`.
//! - A study without cells has an empty `cells/element` (shape `[0]`), no `cells/<value>` and an
//!   empty `cell_values`.
//! - The extent of an output time is the smallest and the largest finite value of the row
//!   process 0 gathered, `[NaN, NaN]` for a row without one.
//! - The arrays of the output times hold NaN (their fill value) until written. Before the
//!   first output time `written` is 0; [`ResultWriter::write`] writes the chunks of an output
//!   time first and then raises `written` (the root attributes are replaced atomically, by a
//!   rename), so a reader of a store being written sees every index below `written` complete.
//!   The last output time sets `complete`. A run which ends early leaves `complete` false.
//!
//! Process 0 writes the store, its chunks on the threads of the run ([`Simulation::parallel`]; the
//! bytes of a chunk do not depend on their number); the others take part in the gathers
//! ([`mesh::Mesh::canonical`], [`mesh::Mesh::gather_vertex_values`],
//! [`mesh::Mesh::gather_element_values`]). Every error of the writer is met by every process and
//! carries the context [`OnEveryProcess`] (process 0 tells the others when it cannot write). The
//! writer only reads the simulation: a run with a store has the same results as one without.

use std::path::Path;
#[cfg(not(target_os = "wasi"))]
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
#[cfg(not(target_os = "wasi"))]
use contracts::RunInfo;
use contracts::{RESULT_VERSION, ResultField, ResultMeta, ResultTag};
#[cfg(not(target_os = "wasi"))]
use mesh::CanonicalTag;
use mesh::{CanonicalMesh, MeshError};
use mesher::MeshQuality;
#[cfg(not(target_os = "wasi"))]
use parallel::Parallel;
use petsc::Comm;
#[cfg(not(target_os = "wasi"))]
use serde_json::Value;
#[cfg(not(target_os = "wasi"))]
use zarrs::array::codec::ZstdCodec;
#[cfg(not(target_os = "wasi"))]
use zarrs::array::{Array, ArrayBuilder, ArraySubset, CodecOptions, DataType, data_type};
#[cfg(not(target_os = "wasi"))]
use zarrs::filesystem::FilesystemStore;
#[cfg(not(target_os = "wasi"))]
use zarrs::group::{Group, GroupBuilder};

use crate::properties::{self, LocalProperty, Location, Property};
use crate::raster::Raster;
#[cfg(not(target_os = "wasi"))]
use crate::totals::Total;
use crate::{OnEveryProcess, Simulation};

/// The name of the store in the output directory.
#[cfg(not(target_os = "wasi"))]
pub const RESULT_STORE: &str = "result.zarr";

/// The units of every field.
const FIELD_UNITS: &str = "mM";

/// The units of `flow/pressure`.
#[cfg(not(target_os = "wasi"))]
const PRESSURE_UNITS: &str = "Pa";

/// The units of `flow/velocity`.
#[cfg(not(target_os = "wasi"))]
const VELOCITY_UNITS: &str = "um/s";

/// The units of the lengths of `vessels`.
#[cfg(not(target_os = "wasi"))]
const LENGTH_UNITS: &str = "um";

/// The zstd level of every array: fast, about as small as higher levels for these values.
#[cfg(not(target_os = "wasi"))]
const ZSTD_LEVEL: i32 = 3;

/// The side of the chunks of the raster arrays, in pixels.
#[cfg(not(target_os = "wasi"))]
const RASTER_CHUNK: u64 = 256;

/// The context of every error of the layout and the writer: of the store of `slidesim run`, or
/// of the arrays in memory of the browser build, which writes no store.
#[cfg(not(target_os = "wasi"))]
pub(crate) const CANNOT_WRITE: OnEveryProcess = OnEveryProcess("cannot write result.zarr");
#[cfg(target_os = "wasi")]
pub(crate) const CANNOT_WRITE: OnEveryProcess = OnEveryProcess("cannot set up the result arrays");

/// Writes the store of a run, output time by output time (see the module).
#[cfg(not(target_os = "wasi"))]
pub struct ResultWriter {
    /// The store, on process 0.
    store: Option<Store>,
    /// The output times, `time.outputs` of the study.
    times: Vec<f64>,
    /// The index of the output time written next.
    next: usize,
    /// The study file of the run, which the run information names.
    study: std::path::PathBuf,
}

/// An extents array `[T, 2]`, one chunk: the rows are kept here and the chunk is replaced whole
/// at each output time, by a rename, so that a reader never sees a half written chunk.
#[cfg(not(target_os = "wasi"))]
struct ExtentArray {
    /// The array in the store (its path and metadata).
    array: Array<FilesystemStore>,
    /// The same array in the scratch directory, where the chunk is encoded.
    scratch: Array<FilesystemStore>,
    /// The rows, `[T, 2]` flat, NaN for the output times not written.
    rows: Vec<f64>,
}

/// The directory the chunks of the extents are encoded in; removed when dropped.
#[cfg(not(target_os = "wasi"))]
struct Scratch(std::path::PathBuf);

#[cfg(not(target_os = "wasi"))]
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(not(target_os = "wasi"))]
impl ExtentArray {
    /// Sets the [`extent`] of `values` as the row `t` and replaces the chunk in the store `dir`
    /// with all the rows: encoded in `scratch` (the same array there), then renamed over it. An
    /// all NaN chunk (no finite value so far) is written like any other.
    fn replace_row(
        &mut self,
        dir: &Path,
        scratch: &Path,
        t: u64,
        values: &[f64],
        options: &CodecOptions,
    ) -> Result<()> {
        let t = t as usize;
        self.rows[2 * t..2 * t + 2].copy_from_slice(&extent(values));
        let path = self.array.path().to_string();
        let path = path.trim_start_matches('/');
        let context = || format!("cannot write {path} at {t}");
        self.scratch
            .store_chunk_opt(&[0, 0], self.rows.as_slice(), options)
            .with_context(context)?;
        let chunk = Path::new(path).join("c/0/0");
        let target = dir.join(&chunk);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).with_context(context)?;
        }
        std::fs::rename(scratch.join(&chunk), &target).with_context(context)
    }
}

/// The scratch directory in the store directory, for the chunks of the extents.
#[cfg(not(target_os = "wasi"))]
const SCRATCH: &str = ".scratch";

/// The open store on process 0.
#[cfg(not(target_os = "wasi"))]
struct Store {
    /// The directory of the store.
    dir: std::path::PathBuf,
    meta: ResultMeta,
    /// `fields/<id>` of each field, in the order of the fields.
    fields: Vec<Array<FilesystemStore>>,
    /// `cells/<value>` of each cell value, in the order of the values.
    cells: Vec<Array<FilesystemStore>>,
    /// `extents/fields/<id>` of each field and `extents/cells/<value>` of each cell value, in
    /// their orders.
    extents: [Vec<ExtentArray>; 2],
    /// The directory the chunks of the extents are encoded in before they replace those of the
    /// store (removed with the store).
    scratch: Option<Scratch>,
    /// The storage of the store and of the scratch directory, for the arrays of `totals`, which
    /// are made when their names appear.
    storage: Arc<FilesystemStore>,
    scratch_storage: Option<Arc<FilesystemStore>>,
    /// `totals/<name>` of each total so far, in the order of `totals`'s attribute `names`.
    totals: Vec<(String, TotalArray)>,
    /// The element ids of the cells, `cells/element`.
    cell_elements: Vec<u64>,
    /// The raster pyramid, with its arrays `raster/<field>/<level>` of each field (in the order
    /// of the fields) and level.
    raster: Option<(Raster, Vec<Vec<Array<FilesystemStore>>>)>,
    /// The threads the chunks are written on, and the codec options of as many.
    parallel: Parallel,
    options: CodecOptions,
}

/// Everything in a store ([`read_result`]).
#[cfg(not(target_os = "wasi"))]
#[derive(Debug, Clone, PartialEq)]
pub struct ResultData {
    /// The root attributes.
    pub meta: ResultMeta,
    /// `time`.
    pub time: Vec<f64>,
    /// `mesh/*`: the canonical mesh of `meta.dimension`, with the tags of `meta.tags` (each
    /// with its cells, `mesh/tags/<name>`, or its facets, `mesh/facets/<name>`).
    pub mesh: CanonicalMesh,
    /// `fields/<id>` of each field of `meta.fields`: its id and its `[T, V]` values, row by row.
    pub fields: Vec<(String, Vec<f64>)>,
    /// `cells/element`.
    pub cell_elements: Vec<u64>,
    /// `cells/<value>` of each name of `meta.cell_values`: the name and the `[T, C]` values, row
    /// by row.
    pub cells: Vec<(String, Vec<f64>)>,
    /// `extents/*`: the range of each field and each cell value per output time.
    pub extents: Extents,
    /// `raster/<field>/<level>` of each field of `meta.fields` when `meta.raster` is set (else
    /// empty): the id and, per level, the `[T, rows, cols]` values, row by row.
    pub rasters: Vec<(String, Vec<Vec<f32>>)>,
    /// `flow/*`, if the store has the group `flow`.
    pub flow: Option<FlowData>,
    /// `vessels/*`, if the store has the group `vessels`.
    pub vessels: Option<VesselData>,
    /// `properties/<name>` of each name of the attribute `names` of the group `properties`, in
    /// its order; empty without the group.
    pub properties: Vec<Property>,
    /// `totals/<name>` of each name of the attribute `names` of the group `totals`, in its order;
    /// empty without the group.
    pub totals: Vec<Total>,
    /// The attributes of the group `run`, if the store has it.
    pub run: Option<RunInfo>,
}

/// `extents/fields/<id>` of each field of `meta.fields` and `extents/cells/<value>` of each name
/// of `meta.cell_values`: the id or the name and the `[T, 2]` values, row by row (`[smallest,
/// largest]` per output time).
#[cfg(not(target_os = "wasi"))]
#[derive(Debug, Clone, PartialEq)]
pub struct Extents {
    pub fields: Vec<(String, Vec<f64>)>,
    pub cells: Vec<(String, Vec<f64>)>,
}

/// The extent of `values`: their smallest and their largest finite value, `[NaN, NaN]` without
/// one.
pub fn extent(values: &[f64]) -> [f64; 2] {
    values
        .iter()
        .filter(|v| v.is_finite())
        .fold([f64::NAN, f64::NAN], |[lo, hi], &v| [lo.min(v), hi.max(v)])
}

/// `flow/*`: the steady Darcy perfusion in the order of the canonical mesh (see the module).
#[derive(Debug, Clone, PartialEq)]
pub struct FlowData {
    /// `flow/pressure`: the pressure (Pa) at each canonical vertex, `[V]`.
    pub pressure: Vec<f64>,
    /// `flow/velocity`: the mean of the conservative velocity (um/s) over each canonical cell,
    /// `[N, dim]` row by row.
    pub velocity: Vec<f64>,
}

/// `vessels/*`: the segments of the vessel trees of a `vessels` scene (see the module).
#[derive(Debug, Clone, PartialEq)]
pub struct VesselData {
    /// `vessels/start`: the first node of each segment (um), `[n, 3]` row by row.
    pub start: Vec<f64>,
    /// `vessels/end`: the second node of each segment (um), `[n, 3]` row by row.
    pub end: Vec<f64>,
    /// `vessels/radius`: the radius of each segment (um), `[n]`.
    pub radius: Vec<f64>,
    /// `vessels/tree`: the index in `trees` of the tree of each segment, `[n]`.
    pub tree: Vec<u8>,
    /// The attribute `trees` of the group `vessels`: the letter of each tree which has segments, in
    /// the order of their first segment.
    pub trees: Vec<String>,
}

impl VesselData {
    /// The segments of the vessel trees of `mesh`, on process 0 when it generated the mesh of a
    /// `vessels` scene ([`mesh::Mesh::generated`], whose report lists every segment); `None`
    /// otherwise, and for a report without segments (the mesh of a `mesh.json`, which does not
    /// carry them). Not collective.
    fn of(mesh: &mesh::Mesh) -> Option<VesselData> {
        let Some((_, MeshQuality::Tetrahedra(quality))) = mesh.generated() else {
            return None;
        };
        let segments = &quality.vessels.as_ref()?.segments;
        if segments.is_empty() {
            return None;
        }
        let mut trees: Vec<String> = Vec::new();
        let mut data = VesselData {
            start: Vec::with_capacity(3 * segments.len()),
            end: Vec::with_capacity(3 * segments.len()),
            radius: Vec::with_capacity(segments.len()),
            tree: Vec::with_capacity(segments.len()),
            trees: Vec::new(),
        };
        for segment in segments {
            let index = match trees.iter().position(|t| *t == segment.tree) {
                Some(index) => index,
                None => {
                    trees.push(segment.tree.clone());
                    trees.len() - 1
                }
            };
            data.start.extend(segment.a_um);
            data.end.extend(segment.b_um);
            data.radius.push(segment.radius_um);
            data.tree
                .push(u8::try_from(index).expect("at most four trees"));
        }
        data.trees = trees;
        Some(data)
    }
}

/// What `result/2` holds of a simulation apart from the values of its output times, on process 0:
/// the root attributes before the first output time (`written` 0), the canonical finest mesh,
/// the element ids of the cells (`cells/element`), the raster of `result.raster` (if any), the
/// steady flow (if the study has perfusion), the vessel trees (of a `vessels` scene) and the fixed
/// properties.
/// [`ResultWriter`] writes it into the store; the browser build serves it from memory.
#[derive(Debug, Clone)]
pub struct ResultLayout {
    pub meta: ResultMeta,
    pub canonical: CanonicalMesh,
    pub cell_elements: Vec<u64>,
    pub raster: Option<Raster>,
    pub flow: Option<FlowData>,
    pub vessels: Option<VesselData>,
    pub properties: Vec<Property>,
}

impl ResultLayout {
    /// The layout of `simulation`, run from the study file `study` (only its file name is kept,
    /// see the module): `Some` on process 0, `None` on the others. Makes the canonical mesh,
    /// which the gathers of the vertex values need first, and gathers the flow. Collective.
    ///
    /// Errors (on every process): a tag or a cell value whose name cannot name an array (empty,
    /// with a `/`, `.` or `..`, starting with `__`, or a cell value `element`), the gathers, a
    /// raster which cannot be made (a 3D mesh has none: [`Simulation::check_result_options`]
    /// refuses it first).
    pub fn new(simulation: &Simulation, study: &Path) -> Result<Option<ResultLayout>> {
        let comm = simulation.mesh().finest().comm();
        let dimension = simulation.mesh().dimension();
        let names = simulation.cell_value_names();
        check_names(simulation.mesh().tags(), dimension, &names)
            .map_err(|e| e.context(CANNOT_WRITE))?;
        let canonical = simulation.mesh().canonical().map_err(mesh_error)?;
        let cell_elements = match simulation.cell_values() {
            Some((ids, table)) => simulation
                .mesh()
                .gather_element_values(ids, &table, names.len())
                .map_err(mesh_error)?
                .map(|(ids, _)| ids),
            None => Some(Vec::new()),
        };
        // `Some(None)` on the processes but 0 with a flow.
        let flow = match simulation.flow() {
            Some(flow) => Some(gather_flow(simulation.mesh(), flow)?),
            None => None,
        };
        let local = gather_properties(simulation.mesh(), simulation.local_properties())?;
        let file_name = |path: &Path| {
            path.file_name().map_or_else(
                || path.display().to_string(),
                |n| n.to_string_lossy().into_owned(),
            )
        };
        let study_data = simulation.study();
        let times = study_data.time.outputs.clone();
        let layout = match (canonical, cell_elements) {
            (Some(canonical), Some(cell_elements)) => {
                let raster = study_data
                    .result
                    .as_ref()
                    .and_then(|r| r.raster.as_ref())
                    .map(|r| Raster::new(&canonical, r.um_per_px, r.origin_um, r.levels))
                    .transpose()
                    .context("cannot make the raster");
                Some(raster.map(|raster| {
                    let flow = flow.flatten();
                    let vessels = VesselData::of(simulation.mesh());
                    let mut properties = vec![properties::volume(&canonical)];
                    properties.extend(properties::mesh_porosity(simulation.mesh(), &canonical));
                    properties.extend(local.into_iter().flatten());
                    let meta = ResultMeta {
                        version: RESULT_VERSION.to_string(),
                        study: file_name(study),
                        scene: file_name(&study_data.scene),
                        dimension: dimension as u32,
                        refinements: study_data.mesh.refinements,
                        complete: times.is_empty(),
                        times,
                        written: 0,
                        fields: simulation
                            .field_ids()
                            .into_iter()
                            .map(|id| ResultField {
                                id: id.to_string(),
                                units: FIELD_UNITS.to_string(),
                            })
                            .collect(),
                        cell_values: names,
                        tags: canonical
                            .tags
                            .iter()
                            .filter(|t| is_written(t.dim, dimension))
                            .map(|t| ResultTag {
                                name: t.name.clone(),
                                dim: u32::from(t.dim),
                            })
                            .collect(),
                        raster: raster.as_ref().map(Raster::meta),
                        slide: simulation.slide().cloned(),
                        flow: flow.is_some(),
                        vessels: vessels.is_some(),
                        properties: !properties.is_empty(),
                        // The writer writes both, the browser build serves both.
                        totals: true,
                        run: true,
                    };
                    if let Some(flow) = &flow {
                        assert_eq!(
                            flow.velocity.len(),
                            canonical.cell_count() * dimension,
                            "a velocity per canonical cell"
                        );
                    }
                    ResultLayout {
                        meta,
                        canonical,
                        cell_elements,
                        raster,
                        flow,
                        vessels,
                        properties,
                    }
                }))
            }
            _ => None,
        };
        on_every_process(&comm, layout.transpose())
    }
}

#[cfg(not(target_os = "wasi"))]
impl ResultWriter {
    /// Makes the store `<out>/result.zarr` of `simulation`, run from the study file `study`
    /// (only its file name is kept): an earlier store there is removed whole, then the mesh, the
    /// output times, the flow and the vessel trees (if any) and the arrays of the fields, the
    /// cells and their extents are written, no output time yet (`written` 0). Makes the
    /// canonical mesh, which the gathers of the vertex values need first. `out` is created if
    /// missing. Collective.
    ///
    /// Errors (on every process): a tag or a cell value whose name cannot name an array (empty,
    /// with a `/`, `.` or `..`, starting with `__`, or a cell value `element`), the gathers, the
    /// store cannot be written.
    pub fn create(out: &Path, simulation: &Simulation, study: &Path) -> Result<ResultWriter> {
        let times = simulation.study().time.outputs.clone();
        let comm = simulation.mesh().finest().comm();
        let parallel = simulation.parallel();
        let totals = simulation.totals();
        let run = simulation.run_info(study);
        let store = ResultLayout::new(simulation, study)?.map(|layout| {
            parallel.run(|| {
                let mut store = Store::create(&out.join(RESULT_STORE), layout, parallel.clone())?;
                store.write_totals(&totals)?;
                store.write_run(&run)?;
                Ok(store)
            })
        });
        let store = on_every_process(&comm, store.transpose())?;
        Ok(ResultWriter {
            store,
            times,
            next: 0,
            study: study.to_path_buf(),
        })
    }

    /// Writes the run information of `simulation` after its end ([`Simulation::next_output`]
    /// returned `None`) into the group `run`: the phases of the whole run and when it finished.
    /// A run which ends early keeps the information of its start. Collective.
    ///
    /// Errors (on every process): the store cannot be written.
    pub fn finish(&mut self, simulation: &Simulation) -> Result<()> {
        let comm = simulation.mesh().finest().comm();
        let written = match &self.store {
            Some(store) => store.write_run(&simulation.run_info(&self.study)),
            None => Ok(()),
        };
        on_every_process(&comm, written.map(|()| None::<()>))?;
        Ok(())
    }

    /// Writes the output time `index` of `simulation`, which is there (the index
    /// [`Simulation::next_output`] returned last): each field at the canonical vertices and each
    /// cell value, with their extents, then `written = index + 1`, and `complete` with the last
    /// output time. The output times are written in turn, from 0. Collective.
    ///
    /// Errors (on every process): `index` is not the output time to write next or the
    /// simulation is not at it, the gathers, the store cannot be written.
    pub fn write(&mut self, simulation: &Simulation, index: usize) -> Result<()> {
        if index != self.next {
            return Err(cannot_write(format!(
                "the output time {index} is not the one to write next, {}",
                self.next
            )));
        }
        if self.times.get(index) != Some(&simulation.time()) {
            return Err(cannot_write(format!(
                "the simulation is not at the output time {index} (it is at {} s)",
                simulation.time()
            )));
        }
        let comm = simulation.mesh().finest().comm();
        let mesh = simulation.mesh();
        // Process 0 writes what it gets until it fails; every process takes part in every
        // gather regardless, and they agree at the end.
        let mut written: Result<()> = Ok(());
        let t = index as u64;
        for field in 0..simulation.field_ids().len() {
            let values = simulation.field_values(field)?;
            let gathered = mesh.gather_vertex_values(&values).map_err(mesh_error)?;
            if let (Some(values), Some(store), Ok(())) = (gathered, &mut self.store, &written) {
                written = store
                    .write_row(&store.fields[field], t, &values)
                    .and_then(|()| store.write_extent(0, field, t, &values))
                    .and_then(|()| store.write_raster(field, t, &values));
            }
        }
        if let Some((ids, table)) = simulation.cell_values() {
            let width = simulation.cell_value_names().len();
            let gathered = mesh
                .gather_element_values(ids, &table, width)
                .map_err(mesh_error)?;
            if let (Some((ids, table)), Some(store), Ok(())) = (gathered, &mut self.store, &written)
            {
                written = store.write_cells(t, &ids, &table);
            }
        }
        if let (Some(store), Ok(())) = (&mut self.store, &written) {
            written = store.write_totals(&simulation.totals());
        }
        if let (Some(store), Ok(())) = (&mut self.store, &written) {
            store.meta.written = index + 1;
            store.meta.complete = store.meta.written == store.meta.times.len();
            written = store.write_meta();
        }
        on_every_process(&comm, written.map(|()| None::<()>))?;
        self.next += 1;
        Ok(())
    }
}

/// The pressure of `flow` at the vertices and the mean of its conservative velocity over the
/// cells of the finest level of `mesh`, gathered on process 0 in the order of the canonical mesh
/// ([`mesh::Mesh::canonical`] first): `Some` on process 0, `None` on the others. The cells are
/// gathered by their fine element ids, which order the canonical cells. Collective.
fn gather_flow(mesh: &mesh::Mesh, flow: &pde::Flow) -> Result<Option<FlowData>> {
    let dim = mesh.dimension();
    let pressure = mesh
        .gather_vertex_values(&flow.vertex_pressure()?)
        .map_err(mesh_error)?;
    let level = mesh.levels().len() - 1;
    let means = flow.cell_velocity();
    let ids: Vec<u64> = (0..means.len())
        .map(|cell| mesh.fine_element_id(level, cell))
        .collect();
    let values: Vec<f64> = means.iter().flat_map(|u| u[..dim].to_vec()).collect();
    let rows = mesh
        .gather_element_values(&ids, &values, dim)
        .map_err(mesh_error)?;
    Ok(pressure
        .zip(rows)
        .map(|(pressure, (_, velocity))| FlowData { pressure, velocity }))
}

/// The local properties `local` of the finest level of `mesh` gathered on process 0 in the order
/// of the canonical mesh, the cells by their fine element ids: `Some` on process 0, `None` on the
/// others. Collective.
fn gather_properties(mesh: &mesh::Mesh, local: &[LocalProperty]) -> Result<Option<Vec<Property>>> {
    let level = mesh.levels().len() - 1;
    let mut gathered = Vec::with_capacity(local.len());
    for property in local {
        let values = match property.location {
            Location::Point => mesh
                .gather_vertex_values(&property.values)
                .map_err(mesh_error)?,
            Location::Cell => {
                let ids: Vec<u64> = (0..property.values.len())
                    .map(|cell| mesh.fine_element_id(level, cell))
                    .collect();
                mesh.gather_element_values(&ids, &property.values, 1)
                    .map_err(mesh_error)?
                    .map(|(_, values)| values)
            }
        };
        gathered.push(values.map(|values| Property {
            name: property.name.clone(),
            units: property.units.clone(),
            description: property.description.clone(),
            location: property.location,
            values,
        }));
    }
    Ok(gathered.into_iter().collect())
}

/// An error of the writer of the message `message`, which every process has.
#[cfg(not(target_os = "wasi"))]
fn cannot_write(message: String) -> anyhow::Error {
    anyhow!(message).context(CANNOT_WRITE)
}

#[cfg(not(target_os = "wasi"))]
impl Store {
    /// Makes the store of `layout` in the directory `dir` (removed first, if there): the root
    /// attributes, the mesh, the output times, the flow and the vessel trees (if any) and the
    /// arrays of the fields and of the cells of its elements, its chunks written on the threads
    /// of `parallel` (in the pool: in [`Parallel::run`]).
    fn create(dir: &Path, layout: ResultLayout, parallel: Parallel) -> Result<Store> {
        let ResultLayout {
            meta,
            canonical,
            cell_elements,
            raster,
            flow,
            vessels,
            properties,
        } = layout;
        let canonical = &canonical;
        if dir.is_dir() {
            std::fs::remove_dir_all(dir)
        } else if dir.exists() {
            std::fs::remove_file(dir)
        } else {
            Ok(())
        }
        .with_context(|| format!("cannot remove the earlier {}", dir.display()))?;
        std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
        let storage = Arc::new(FilesystemStore::new(dir)?);
        let options = codec_options(&parallel);
        let store = Store {
            dir: dir.to_path_buf(),
            meta,
            fields: Vec::new(),
            cells: Vec::new(),
            extents: [Vec::new(), Vec::new()],
            scratch: None,
            storage: storage.clone(),
            scratch_storage: None,
            totals: Vec::new(),
            cell_elements,
            raster: None,
            parallel,
            options,
        };
        let options = &store.options;
        store.write_meta()?;
        let groups = [
            "/mesh",
            "/mesh/tags",
            "/mesh/facets",
            "/fields",
            "/cells",
            "/extents",
            "/extents/fields",
            "/extents/cells",
        ];
        for group in groups
            .into_iter()
            .chain(raster.is_some().then_some("/raster"))
            .chain(flow.is_some().then_some("/flow"))
            .chain((!properties.is_empty()).then_some("/properties"))
        {
            GroupBuilder::new()
                .build(storage.clone(), group)?
                .store_metadata()?;
        }
        let whole = |storage: &Arc<FilesystemStore>, path: &str, shape: Vec<u64>, data_type| {
            new_array(storage, path, shape.clone(), shape, data_type)
        };
        let t = store.meta.times.len() as u64;
        whole(&storage, "/time", vec![t], data_type::float64())?.store_chunk_opt(
            &[0],
            store.meta.times.as_slice(),
            options,
        )?;
        let dim = canonical.dimension as u64;
        let v = canonical.vertex_count() as u64;
        whole(
            &storage,
            "/mesh/vertices",
            vec![v, dim],
            data_type::float64(),
        )?
        .store_chunk_opt(&[0, 0], canonical.vertices.as_slice(), options)?;
        let n = canonical.cell_count() as u64;
        whole(
            &storage,
            "/mesh/cells",
            vec![n, dim + 1],
            data_type::uint32(),
        )?
        .store_chunk_opt(&[0, 0], canonical.cells.as_slice(), options)?;
        whole(&storage, "/mesh/element", vec![n], data_type::uint64())?.store_chunk_opt(
            &[0],
            canonical.element.as_slice(),
            options,
        )?;
        for tag in &canonical.tags {
            if u64::from(tag.dim) == dim {
                let path = format!("/mesh/tags/{}", tag.name);
                let k = tag.cells.len() as u64;
                let array = whole(&storage, &path, vec![k], data_type::uint32())?;
                if k > 0 {
                    array.store_chunk_opt(&[0], tag.cells.as_slice(), options)?;
                }
            } else if u64::from(tag.dim) + 1 == dim {
                let path = format!("/mesh/facets/{}", tag.name);
                let k = tag.facets.len() as u64 / dim;
                let array = whole(&storage, &path, vec![k, dim], data_type::uint32())?;
                if k > 0 {
                    array.store_chunk_opt(&[0, 0], tag.facets.as_slice(), options)?;
                }
            }
        }
        let units = |units: &str| serde_json::json!({ "units": units });
        if let Some(flow) = &flow {
            described_array(
                &storage,
                "/flow/pressure",
                vec![v],
                data_type::float64(),
                units(PRESSURE_UNITS),
            )?
            .store_chunk_opt(&[0], flow.pressure.as_slice(), options)?;
            described_array(
                &storage,
                "/flow/velocity",
                vec![n, dim],
                data_type::float64(),
                units(VELOCITY_UNITS),
            )?
            .store_chunk_opt(&[0, 0], flow.velocity.as_slice(), options)?;
        }
        if let Some(vessels) = &vessels {
            let mut group = GroupBuilder::new().build(storage.clone(), "/vessels")?;
            group
                .attributes_mut()
                .insert("trees".to_string(), serde_json::json!(vessels.trees));
            group.store_metadata()?;
            let k = vessels.radius.len() as u64;
            for (path, nodes) in [
                ("/vessels/start", &vessels.start),
                ("/vessels/end", &vessels.end),
            ] {
                described_array(
                    &storage,
                    path,
                    vec![k, 3],
                    data_type::float64(),
                    units(LENGTH_UNITS),
                )?
                .store_chunk_opt(&[0, 0], nodes.as_slice(), options)?;
            }
            described_array(
                &storage,
                "/vessels/radius",
                vec![k],
                data_type::float64(),
                units(LENGTH_UNITS),
            )?
            .store_chunk_opt(&[0], vessels.radius.as_slice(), options)?;
            described_array(
                &storage,
                "/vessels/tree",
                vec![k],
                data_type::uint8(),
                serde_json::json!({}),
            )?
            .store_chunk_opt(&[0], vessels.tree.as_slice(), options)?;
        }
        if !properties.is_empty() {
            let names: Vec<&str> = properties.iter().map(|p| p.name.as_str()).collect();
            let mut group = GroupBuilder::new().build(storage.clone(), "/properties")?;
            group
                .attributes_mut()
                .insert("names".to_string(), serde_json::json!(names));
            group.store_metadata()?;
            for property in &properties {
                let length = match property.location {
                    Location::Cell => n,
                    Location::Point => v,
                };
                described_array(
                    &storage,
                    &format!("/properties/{}", property.name),
                    vec![length],
                    data_type::float64(),
                    serde_json::json!({
                        "units": property.units,
                        "description": property.description,
                        "location": property.location.as_str(),
                    }),
                )?
                .store_chunk_opt(&[0], property.values.as_slice(), options)?;
            }
        }
        let c = store.cell_elements.len() as u64;
        let elements = whole(&storage, "/cells/element", vec![c], data_type::uint64())?;
        if c > 0 {
            elements.store_chunk_opt(&[0], store.cell_elements.as_slice(), options)?;
        }
        let per_time = |path: String, n: u64| {
            new_array(
                &storage,
                &path,
                vec![t, n],
                vec![1, n],
                data_type::float64(),
            )
        };
        let fields = store
            .meta
            .fields
            .iter()
            .map(|f| per_time(format!("/fields/{}", f.id), v))
            .collect::<Result<_>>()?;
        let cells = store
            .meta
            .cell_values
            .iter()
            .map(|name| per_time(format!("/cells/{name}"), c))
            .collect::<Result<_>>()?;
        let scratch_dir = dir.join(SCRATCH);
        std::fs::create_dir_all(&scratch_dir)
            .with_context(|| format!("cannot create {}", scratch_dir.display()))?;
        let scratch = Scratch(scratch_dir.clone());
        let scratch_storage = Arc::new(FilesystemStore::new(&scratch_dir)?);
        let extent_array = |path: String| -> Result<ExtentArray> {
            let shape = vec![t, 2];
            let array = new_array(
                &storage,
                &path,
                shape.clone(),
                shape.clone(),
                data_type::float64(),
            )?;
            let temp = build_array(
                &scratch_storage,
                &path,
                shape.clone(),
                shape,
                data_type::float64(),
            )?;
            Ok(ExtentArray {
                array,
                scratch: temp,
                rows: vec![f64::NAN; 2 * t as usize],
            })
        };
        let field_extents = store
            .meta
            .fields
            .iter()
            .map(|f| extent_array(format!("/extents/fields/{}", f.id)))
            .collect::<Result<_>>()?;
        let cell_extents = store
            .meta
            .cell_values
            .iter()
            .map(|name| extent_array(format!("/extents/cells/{name}")))
            .collect::<Result<_>>()?;
        let raster = match raster {
            Some(raster) => {
                let mut arrays = Vec::new();
                for field in &store.meta.fields {
                    GroupBuilder::new()
                        .build(storage.clone(), &format!("/raster/{}", field.id))?
                        .store_metadata()?;
                    let mut levels = Vec::new();
                    for (k, [rows, cols]) in raster.meta().shapes.into_iter().enumerate() {
                        levels.push(new_array(
                            &storage,
                            &format!("/raster/{}/{k}", field.id),
                            vec![t, rows, cols],
                            vec![1, RASTER_CHUNK, RASTER_CHUNK],
                            data_type::float32(),
                        )?);
                    }
                    arrays.push(levels);
                }
                Some((raster, arrays))
            }
            None => None,
        };
        Ok(Store {
            fields,
            cells,
            extents: [field_extents, cell_extents],
            scratch: Some(scratch),
            scratch_storage: Some(scratch_storage),
            raster,
            ..store
        })
    }

    /// Writes the totals `totals` (all output times, see [`crate::totals`]): each `totals/<name>`
    /// whole, an array made for a name not there before, its chunk encoded in the scratch
    /// directory and renamed over the one of the store; then the attribute `names` of the group
    /// `totals`, by a rename of its `zarr.json`. A reader sees each array and the names whole,
    /// the ones before or the ones after.
    fn write_totals(&mut self, totals: &[Total]) -> Result<()> {
        let (Some(scratch), Some(scratch_storage)) = (&self.scratch, &self.scratch_storage) else {
            return Err(anyhow!("the store has no scratch directory"));
        };
        let t = self.meta.times.len() as u64;
        for total in totals {
            let at = match self.totals.iter().position(|(name, _)| *name == total.name) {
                Some(at) => at,
                None => {
                    let path = format!("/totals/{}", total.name);
                    let attributes = serde_json::json!({
                        "units": total.units,
                        "description": total.description,
                    });
                    let array = described_array(
                        &self.storage,
                        &path,
                        vec![t],
                        data_type::float64(),
                        attributes,
                    )?;
                    let scratch = build_array(
                        scratch_storage,
                        &path,
                        vec![t],
                        vec![t],
                        data_type::float64(),
                    )?;
                    self.totals
                        .push((total.name.clone(), TotalArray { array, scratch }));
                    self.totals.len() - 1
                }
            };
            self.totals[at]
                .1
                .replace(&self.dir, &scratch.0, &total.values, &self.options)?;
        }
        let names: Vec<&str> = self.totals.iter().map(|(name, _)| name.as_str()).collect();
        replace_json(
            &self.dir.join("totals"),
            &serde_json::json!({
                "zarr_format": 3,
                "node_type": "group",
                "attributes": {"names": names},
            }),
        )
    }

    /// Writes the pyramid of the field `field` at the output time `t` from its nodal `values`
    /// (nothing without a raster).
    fn write_raster(&self, field: usize, t: u64, values: &[f64]) -> Result<()> {
        let Some((raster, arrays)) = &self.raster else {
            return Ok(());
        };
        for (array, level) in arrays[field].iter().zip(raster.pyramid(values)) {
            let shape = array.shape();
            let subset = ArraySubset::new_with_ranges(&[t..t + 1, 0..shape[1], 0..shape[2]]);
            let options = &self.options;
            self.parallel
                .run(|| array.store_array_subset_opt(&subset, level, options))
                .with_context(|| format!("cannot write {} at {t}", array.path()))?;
        }
        Ok(())
    }

    /// Writes the rows `table` of the cells `ids` (one value per cell value) as the output time
    /// `t` of each `cells/<value>`.
    fn write_cells(&mut self, t: u64, ids: &[u64], table: &[f64]) -> Result<()> {
        ensure!(
            ids == self.cell_elements,
            "the cells are not those of cells/element"
        );
        let width = self.cells.len();
        for k in 0..width {
            let column: Vec<f64> = table.iter().skip(k).step_by(width).copied().collect();
            self.write_row(&self.cells[k], t, &column)?;
            self.write_extent(1, k, t, &column)?;
        }
        Ok(())
    }

    /// Sets the [`extent`] of `values` as the row `t` of the extents array `k` of `group` (0:
    /// fields, 1: cells) and replaces its chunk with all the rows: the chunk is encoded in the
    /// scratch directory and renamed over the one of the store, which a reader of the store
    /// being written sees whole, the one before or the one after.
    fn write_extent(&mut self, group: usize, k: usize, t: u64, values: &[f64]) -> Result<()> {
        let Some(scratch) = &self.scratch else {
            return Err(anyhow!("the store has no scratch directory"));
        };
        self.extents[group][k].replace_row(&self.dir, &scratch.0, t, values, &self.options)
    }

    /// Writes `values` as the row `t` of the `[T, n]` array `array` (its chunk `[t, 0]`).
    fn write_row(&self, array: &Array<FilesystemStore>, t: u64, values: &[f64]) -> Result<()> {
        if values.is_empty() {
            return Ok(());
        }
        let options = &self.options;
        self.parallel
            .run(|| array.store_chunk_opt(&[t, 0], values, options))
            .with_context(|| format!("cannot write {} at {t}", array.path()))
    }

    /// Writes the run information `run` as the attributes of the group `run`, atomically
    /// ([`replace_json`]).
    fn write_run(&self, run: &RunInfo) -> Result<()> {
        replace_json(
            &self.dir.join("run"),
            &serde_json::json!({
                "zarr_format": 3,
                "node_type": "group",
                "attributes": run,
            }),
        )
    }

    /// Writes the root attributes, the [`ResultMeta`], atomically ([`replace_json`]).
    fn write_meta(&self) -> Result<()> {
        self.meta.check()?;
        replace_json(
            &self.dir,
            &serde_json::json!({
                "zarr_format": 3,
                "node_type": "group",
                "attributes": self.meta,
            }),
        )
    }
}

/// Writes `json` as `zarr.json` of the directory `dir` (made if missing) atomically: into a file
/// beside it, renamed to it.
#[cfg(not(target_os = "wasi"))]
fn replace_json(dir: &Path, json: &Value) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
    let path = dir.join("zarr.json");
    let partial = dir.join(".zarr.json.partial");
    let mut text = serde_json::to_vec_pretty(json)?;
    text.push(b'\n');
    std::fs::write(&partial, text)
        .with_context(|| format!("cannot write {}", partial.display()))?;
    std::fs::rename(&partial, &path).with_context(|| format!("cannot write {}", path.display()))
}

/// An array `totals/<name>` of `[T]` in one chunk, rewritten whole at each output time.
#[cfg(not(target_os = "wasi"))]
struct TotalArray {
    /// The array in the store (its path and metadata).
    array: Array<FilesystemStore>,
    /// The same array in the scratch directory, where the chunk is encoded.
    scratch: Array<FilesystemStore>,
}

#[cfg(not(target_os = "wasi"))]
impl TotalArray {
    /// Replaces the chunk of the array in the store `dir` with `values`: encoded in `scratch`
    /// (the same array there), then renamed over it.
    fn replace(
        &self,
        dir: &Path,
        scratch: &Path,
        values: &[f64],
        options: &CodecOptions,
    ) -> Result<()> {
        let path = self.array.path().to_string();
        let path = path.trim_start_matches('/');
        let context = || format!("cannot write {path}");
        self.scratch
            .store_chunk_opt(&[0], values, options)
            .with_context(context)?;
        let chunk = Path::new(path).join("c/0");
        let target = dir.join(&chunk);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).with_context(context)?;
        }
        std::fs::rename(scratch.join(&chunk), &target).with_context(context)
    }
}

/// The codec options of the writer: as many threads as `parallel` has, beside the threads of the
/// other processes of the run.
#[cfg(not(target_os = "wasi"))]
fn codec_options(parallel: &Parallel) -> CodecOptions {
    // Chunks equal to the fill value (all NaN: a row without a finite value, a raster outside
    // the mesh) are written, not erased: every chunk below `written` exists in the store.
    CodecOptions::default()
        .with_store_empty_chunks(true)
        .with_concurrent_target(parallel.threads())
}

/// The array `path` of `storage` of shape `shape`, chunks `chunks` (each at least 1) and data
/// type `data_type` (f64, f32, u32, u8 or u64), zstd compressed, its metadata written; floats
/// filled with NaN, integers with 0.
#[cfg(not(target_os = "wasi"))]
fn new_array(
    storage: &Arc<FilesystemStore>,
    path: &str,
    shape: Vec<u64>,
    chunks: Vec<u64>,
    data_type: DataType,
) -> Result<Array<FilesystemStore>> {
    let array = build_array(storage, path, shape, chunks, data_type)?;
    array
        .store_metadata()
        .with_context(|| format!("cannot write the array {path}"))?;
    Ok(array)
}

/// The array `path` of `storage` of shape `shape` in one chunk, as [`new_array`] makes it, with
/// the attributes `attributes` (a JSON object), its metadata written.
#[cfg(not(target_os = "wasi"))]
fn described_array(
    storage: &Arc<FilesystemStore>,
    path: &str,
    shape: Vec<u64>,
    data_type: DataType,
    attributes: Value,
) -> Result<Array<FilesystemStore>> {
    let mut array = build_array(storage, path, shape.clone(), shape, data_type)?;
    if let Value::Object(attributes) = attributes {
        *array.attributes_mut() = attributes;
    }
    array
        .store_metadata()
        .with_context(|| format!("cannot write the array {path}"))?;
    Ok(array)
}

/// The array `path` of `storage` as [`new_array`] makes it, its metadata not written.
#[cfg(not(target_os = "wasi"))]
fn build_array(
    storage: &Arc<FilesystemStore>,
    path: &str,
    shape: Vec<u64>,
    chunks: Vec<u64>,
    data_type: DataType,
) -> Result<Array<FilesystemStore>> {
    let chunks: Vec<u64> = chunks.into_iter().map(|c| c.max(1)).collect();
    let mut builder = if data_type == data_type::float64() {
        ArrayBuilder::new(shape, chunks, data_type, f64::NAN)
    } else if data_type == data_type::float32() {
        ArrayBuilder::new(shape, chunks, data_type, f32::NAN)
    } else if data_type == data_type::uint32() {
        ArrayBuilder::new(shape, chunks, data_type, 0u32)
    } else if data_type == data_type::uint8() {
        ArrayBuilder::new(shape, chunks, data_type, 0u8)
    } else {
        ArrayBuilder::new(shape, chunks, data_type, 0u64)
    };
    builder
        .bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(ZSTD_LEVEL, false))])
        .build(storage.clone(), path)
        .with_context(|| format!("cannot make the array {path}"))
}

/// Whether a tag of dimension `dim` of a mesh of dimension `dimension` is written: a tag of the
/// cells or of their facets.
fn is_written(dim: u8, dimension: usize) -> bool {
    let dim = usize::from(dim);
    dim == dimension || dim + 1 == dimension
}

/// Checks that every tag written (of the cells or the facets of a mesh of dimension
/// `dimension`) and every cell value can name an array: not empty, no `/`, not `.` or `..`, not
/// starting with `__` (reserved by Zarr), and no cell value `element` (the array of the element
/// ids). The same on every process.
fn check_names(tags: &[mesh::Tag], dimension: usize, cell_values: &[String]) -> Result<()> {
    let bad = |name: &str| {
        name.is_empty()
            || name.contains('/')
            || name == "."
            || name == ".."
            || name.starts_with("__")
    };
    for tag in tags {
        ensure!(
            !is_written(tag.dim, dimension) || !bad(&tag.name),
            "the tag '{}' cannot name an array of mesh/tags or mesh/facets (empty, a '/', '.', \
             '..' or a leading '__')",
            tag.name
        );
    }
    for name in cell_values {
        ensure!(
            !bad(name) && name != "element",
            "the cell value '{name}' cannot name an array of cells ('element', empty, a '/', \
             '.', '..' or a leading '__')"
        );
    }
    Ok(())
}

/// A [`MeshError`] of a gather of the writer, with the context [`OnEveryProcess`] if every
/// process has it.
fn mesh_error(e: MeshError) -> anyhow::Error {
    let everywhere = e.is_collective();
    let e = anyhow::Error::new(e);
    if everywhere {
        e.context(CANNOT_WRITE)
    } else {
        e.context(CANNOT_WRITE.0)
    }
}

/// The outcome `local` of process 0 (`None` on the others) on every process: `Ok` with the
/// value of process 0 (`None` on the others), or the error of process 0 on every process, with
/// the context [`OnEveryProcess`]. Collective.
fn on_every_process<T>(comm: &Comm, local: Result<Option<T>>) -> Result<Option<T>> {
    let mut message = match &local {
        Err(e) => format!("{e:#}").into_bytes(),
        Ok(_) => Vec::new(),
    };
    let failed = comm.max_int(local.is_err().into())?;
    if failed == 0 {
        return local;
    }
    comm.broadcast_bytes(0, &mut message)?;
    Err(anyhow!(String::from_utf8_lossy(&message).into_owned()).context(CANNOT_WRITE))
}

/// Everything in the store `path` (`<out>/result.zarr`), for tests and tools: the root
/// attributes, checked ([`ResultMeta::check`]), and every array they name. Not collective.
///
/// Errors: the store cannot be read, or does not hold what its attributes name.
#[cfg(not(target_os = "wasi"))]
pub fn read_result(path: &Path) -> Result<ResultData> {
    let context = || format!("cannot read {}", path.display());
    let storage = Arc::new(FilesystemStore::new(path).with_context(context)?);
    let root = Group::open(storage.clone(), "/").with_context(context)?;
    let meta =
        ResultMeta::from_value(Value::Object(root.attributes().clone())).with_context(context)?;
    let t = Some(meta.times.len() as u64);
    let time: Vec<f64> = read_all(&storage, "/time", &[t])?;
    let dim = meta.dimension as u64;
    let vertices: Vec<f64> = read_all(&storage, "/mesh/vertices", &[None, Some(dim)])?;
    let cells: Vec<u32> = read_all(&storage, "/mesh/cells", &[None, Some(dim + 1)])?;
    let n = Some(cells.len() as u64 / (dim + 1));
    let element: Vec<u64> = read_all(&storage, "/mesh/element", &[n])?;
    let v = Some(vertices.len() as u64 / dim);
    let tags = meta
        .tags
        .iter()
        .map(|tag| {
            let of_cells = u64::from(tag.dim) == dim;
            let values: Vec<u32> = if of_cells {
                read_all(&storage, &format!("/mesh/tags/{}", tag.name), &[None])?
            } else {
                let path = format!("/mesh/facets/{}", tag.name);
                read_all(&storage, &path, &[None, Some(dim)])?
            };
            let (cells, facets) = if of_cells {
                (values, Vec::new())
            } else {
                (Vec::new(), values)
            };
            Ok(CanonicalTag {
                name: tag.name.clone(),
                dim: tag.dim as u8,
                cells,
                facets,
            })
        })
        .collect::<Result<_>>()?;
    let fields = meta
        .fields
        .iter()
        .map(|f| {
            Ok((
                f.id.clone(),
                read_all(&storage, &format!("/fields/{}", f.id), &[t, v])?,
            ))
        })
        .collect::<Result<_>>()?;
    let cell_elements: Vec<u64> = read_all(&storage, "/cells/element", &[None])?;
    let c = Some(cell_elements.len() as u64);
    let cell_values = meta
        .cell_values
        .iter()
        .map(|name| {
            Ok((
                name.clone(),
                read_all(&storage, &format!("/cells/{name}"), &[t, c])?,
            ))
        })
        .collect::<Result<_>>()?;
    let extents = |group: &str, names: Vec<&String>| -> Result<Vec<(String, Vec<f64>)>> {
        names
            .into_iter()
            .map(|name| {
                let path = format!("/extents/{group}/{name}");
                Ok((name.clone(), read_all(&storage, &path, &[t, Some(2)])?))
            })
            .collect()
    };
    let extents = Extents {
        fields: extents("fields", meta.fields.iter().map(|f| &f.id).collect())?,
        cells: extents("cells", meta.cell_values.iter().collect())?,
    };
    let rasters = match &meta.raster {
        Some(raster) => meta
            .fields
            .iter()
            .map(|f| {
                let levels = (0..raster.levels)
                    .map(|k| {
                        let [rows, cols] = raster.shapes[k as usize];
                        let shape = [t, Some(rows), Some(cols)];
                        read_all(&storage, &format!("/raster/{}/{k}", f.id), &shape)
                    })
                    .collect::<Result<_>>()?;
                Ok((f.id.clone(), levels))
            })
            .collect::<Result<_>>()?,
        None => Vec::new(),
    };
    let flow = if meta.flow {
        let velocity = read_described(&storage, "/flow/velocity", &[n, Some(dim)], VELOCITY_UNITS)?;
        Some(FlowData {
            pressure: read_described(&storage, "/flow/pressure", &[v], PRESSURE_UNITS)?,
            velocity,
        })
    } else {
        None
    };
    let vessels = if meta.vessels {
        let start = read_described(&storage, "/vessels/start", &[None, Some(3)], LENGTH_UNITS)?;
        let k = Some(start.len() as u64 / 3);
        let end = read_described(&storage, "/vessels/end", &[k, Some(3)], LENGTH_UNITS)?;
        let radius = read_described(&storage, "/vessels/radius", &[k], LENGTH_UNITS)?;
        let tree: Vec<u8> = read_all(&storage, "/vessels/tree", &[k])?;
        let trees: Vec<String> = Group::open(storage.clone(), "/vessels")?
            .attributes()
            .get("trees")
            .and_then(|t| serde_json::from_value(t.clone()).ok())
            .ok_or_else(|| anyhow!("the group vessels has no attribute trees, a list of names"))?;
        ensure!(
            tree.iter().all(|&t| usize::from(t) < trees.len()),
            "vessels/tree has an index past its {} trees",
            trees.len()
        );
        Some(VesselData {
            start,
            end,
            radius,
            tree,
            trees,
        })
    } else {
        None
    };
    let properties = if meta.properties {
        let names: Vec<String> = Group::open(storage.clone(), "/properties")?
            .attributes()
            .get("names")
            .and_then(|names| serde_json::from_value(names.clone()).ok())
            .ok_or_else(|| anyhow!("the group properties has no attribute names, a list"))?;
        names
            .into_iter()
            .map(|name| {
                let path = format!("/properties/{name}");
                let array = Array::open(storage.clone(), &path)
                    .with_context(|| format!("cannot open the array {path}"))?;
                let text = |key: &str| {
                    array
                        .attributes()
                        .get(key)
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .ok_or_else(|| anyhow!("the array {path} has no text attribute {key}"))
                };
                let location = Location::from_name(&text("location")?)
                    .ok_or_else(|| anyhow!("the array {path} is neither at a cell nor a point"))?;
                let length = match location {
                    Location::Cell => n,
                    Location::Point => v,
                };
                Ok(Property {
                    units: text("units")?,
                    description: text("description")?,
                    values: read_all(&storage, &path, &[length])?,
                    location,
                    name,
                })
            })
            .collect::<Result<_>>()?
    } else {
        Vec::new()
    };
    let totals = if meta.totals {
        let names: Vec<String> = Group::open(storage.clone(), "/totals")?
            .attributes()
            .get("names")
            .and_then(|names| serde_json::from_value(names.clone()).ok())
            .ok_or_else(|| anyhow!("the group totals has no attribute names, a list"))?;
        names
            .into_iter()
            .map(|name| {
                let path = format!("/totals/{name}");
                let array = Array::open(storage.clone(), &path)
                    .with_context(|| format!("cannot open the array {path}"))?;
                let text = |key: &str| {
                    array
                        .attributes()
                        .get(key)
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .ok_or_else(|| anyhow!("the array {path} has no text attribute {key}"))
                };
                Ok(Total {
                    units: text("units")?,
                    description: text("description")?,
                    values: read_all(&storage, &path, &[t])?,
                    name,
                })
            })
            .collect::<Result<_>>()?
    } else {
        Vec::new()
    };
    let run = if meta.run {
        let attributes = Value::Object(Group::open(storage.clone(), "/run")?.attributes().clone());
        Some(serde_json::from_value(attributes).context("the attributes of the group run")?)
    } else {
        None
    };
    Ok(ResultData {
        meta,
        time,
        mesh: CanonicalMesh {
            dimension: dim as usize,
            vertices,
            cells,
            element,
            tags,
        },
        fields,
        cell_elements,
        cells: cell_values,
        extents,
        rasters,
        flow,
        vessels,
        properties,
        totals,
        run,
    })
}

/// [`read_all`] of an array of f64 whose attribute `units` is `units`.
#[cfg(not(target_os = "wasi"))]
fn read_described(
    storage: &Arc<FilesystemStore>,
    path: &str,
    shape: &[Option<u64>],
    units: &str,
) -> Result<Vec<f64>> {
    let found = Array::open(storage.clone(), path)
        .with_context(|| format!("cannot open the array {path}"))?
        .attributes()
        .get("units")
        .cloned();
    ensure!(
        found.as_ref().and_then(Value::as_str) == Some(units),
        "the array {path} has the units {found:?}, not {units}"
    );
    read_all(storage, path, shape)
}

/// The values of the whole array `path` of `storage`, row by row; its shape is `shape`, an extent
/// of each dimension (`None`: any).
#[cfg(not(target_os = "wasi"))]
fn read_all<T: zarrs::array::ElementOwned>(
    storage: &Arc<FilesystemStore>,
    path: &str,
    shape: &[Option<u64>],
) -> Result<Vec<T>> {
    let array = Array::open(storage.clone(), path)
        .with_context(|| format!("cannot open the array {path}"))?;
    let found = array.shape();
    ensure!(
        found.len() == shape.len()
            && found
                .iter()
                .zip(shape)
                .all(|(n, s)| s.is_none_or(|s| s == *n)),
        "the array {path} has the shape {found:?}, not {}",
        shape_text(shape)
    );
    let values: Vec<T> = array
        .retrieve_array_subset(&array.subset_all())
        .with_context(|| format!("cannot read the array {path}"))?;
    Ok(values)
}

/// `shape` as text, `_` for any extent: `[4, _]`.
#[cfg(not(target_os = "wasi"))]
fn shape_text(shape: &[Option<u64>]) -> String {
    let extents: Vec<String> = shape
        .iter()
        .map(|s| s.map_or_else(|| "_".to_string(), |n| n.to_string()))
        .collect();
    format!("[{}]", extents.join(", "))
}

#[cfg(test)]
mod tests {
    use super::{ExtentArray, build_array, check_names};
    use std::sync::Arc;
    use zarrs::array::{Array, CodecOptions, data_type};
    use zarrs::filesystem::FilesystemStore;

    fn tag(name: &str, dim: u8) -> mesh::Tag {
        mesh::Tag {
            name: name.to_string(),
            dim,
        }
    }

    /// Tags and cell values name arrays: a name Zarr refuses, or the cell value `element`, is
    /// an error; a tag of points (or of edges in 3D) is not written, so its name does not
    /// matter.
    #[test]
    fn names_of_arrays_are_checked() {
        let values = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        check_names(
            &[tag("portal wall", 1), tag("x/y", 0)],
            2,
            &values(&["A", "_b"]),
        )
        .unwrap();
        // In 3D the tags of the edges are not written either.
        check_names(&[tag("a/b", 1), tag("wall", 2)], 3, &[]).unwrap();
        for bad in ["a/b", ".", "..", "__x", ""] {
            let e = check_names(&[tag(bad, 2)], 2, &[]).unwrap_err();
            assert!(e.to_string().contains(&format!("tag '{bad}'")), "{e}");
            let e = check_names(&[tag(bad, 2)], 3, &[]).unwrap_err();
            assert!(e.to_string().contains(&format!("tag '{bad}'")), "{e}");
            let e = check_names(&[], 2, &values(&[bad])).unwrap_err();
            assert!(
                e.to_string().contains(&format!("cell value '{bad}'")),
                "{e}"
            );
        }
        let e = check_names(&[], 2, &values(&["element"])).unwrap_err();
        assert!(e.to_string().contains("'element'"), "{e}");
    }

    /// A field whose first time has no finite value has the extent `[NaN, NaN]` there: the chunk
    /// of all NaN is written (not erased as one equal to the fill value) and renamed in place,
    /// and a later time widens it.
    #[test]
    fn extents_of_a_row_without_a_finite_value() {
        let dir = std::env::temp_dir().join(format!("slidesim-extents-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (store, scratch) = (dir.join("store"), dir.join("scratch"));
        std::fs::create_dir_all(&store).unwrap();
        std::fs::create_dir_all(&scratch).unwrap();
        let (a, b) = (
            Arc::new(FilesystemStore::new(&store).unwrap()),
            Arc::new(FilesystemStore::new(&scratch).unwrap()),
        );
        let shape = vec![3, 2];
        let path = "/extents/fields/S";
        let array =
            super::new_array(&a, path, shape.clone(), shape.clone(), data_type::float64()).unwrap();
        let temp = build_array(&b, path, shape.clone(), shape, data_type::float64()).unwrap();
        let mut extents = ExtentArray {
            array,
            scratch: temp,
            rows: vec![f64::NAN; 6],
        };
        let options = CodecOptions::default().with_store_empty_chunks(true);
        let reader = Array::open(a.clone(), path).unwrap();
        let read = || reader.retrieve_chunk::<Vec<f64>>(&[0, 0]).unwrap();
        extents
            .replace_row(&store, &scratch, 0, &[f64::NAN, f64::INFINITY], &options)
            .unwrap();
        assert!(read().iter().all(|x| x.is_nan()), "{:?}", read());
        extents
            .replace_row(&store, &scratch, 1, &[2.0, -1.0, f64::NAN], &options)
            .unwrap();
        let rows = read();
        assert!(rows[0].is_nan() && rows[1].is_nan());
        assert_eq!(rows[2..4], [-1.0, 2.0]);
        assert!(rows[4].is_nan());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
