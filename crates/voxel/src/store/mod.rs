//! `result/5`: the store `<out>/result.zarr` of a voxel run ([`Store`]), OME-Zarr 0.5 multiscale
//! images of the voxel grid on Zarr v3.
//!
//! - The root attributes are `{"voxstrata": <contracts::VoxelResultMeta>}`: the contract, the grid,
//!   the output times, the names of the fields and of the properties and, for a run, its record
//!   (`provenance`), its runtimes and its end added as it finishes ([`Store::finish_with`]).
//! - `inputs/<name>`: plain files beside the Zarr nodes, which a Zarr reader ignores: the input
//!   files of a run, by name ([`Store::create`]).
//! - `fields/<name>` (axes `t, z, y, x`) and `properties/<name>` (`z, y, x`) are multiscale image
//!   groups (attribute `ome`, version 0.5): level `k` is the array `<k>` of float32, fill NaN,
//!   whose voxels are `voxel_um * 2^k` wide (the `scale` of the level) and centred `voxel_um *
//!   2^k / 2` past the grid's corner (its `translation`); the time axis is in seconds where the
//!   output times are uniform (scale the step, translation the first time) or one, else the
//!   index of the output time (scale 1, translation 0) without a unit, the times those of the
//!   root's `voxstrata.times`. The levels halve each axis until one fits a
//!   chunk ([`contracts::level_dims`]); a coarse voxel is the weighted mean of its block
//!   ([`multiscale`]). Each array is in chunks of 64^3 voxels (one time each), in shards of up to
//!   4 chunks per space axis, the whole chunks the level needs where fewer
//!   ([`multiscale::shard_dims`]), the chunks of a shard in C order, zstd level 3 within; a
//!   chunk of NaN alone is not stored. The arrays' dimension names are their axes. Each image
//!   group has the attribute `voxstrata`, the description of its image
//!   ([`contracts::ImageInfo`]: its name for people, units, what it shows and how its values
//!   come about), given as the group is made; [`Store::finish`] refuses a store with an image
//!   group without one. Each level's
//!   attribute `range` is `[min, max]` of its finite values (`null` without one); a field's is
//!   a list of those per output time, `null` for a time not written. An image is written at an
//!   output time from a level on to the coarsest, or not at all ([`OutputPlan`]).
//! - `vessels/{start, end, radius, tree, flow}`: per vessel piece of the trees' graph its end
//!   points (um, `[n, 3]`), its radius (um), its tree (u8, an index into the attribute `trees`
//!   of the group `vessels`, the letters of the trees in the order of their first piece) and
//!   the flow through it (um^3/s), each with the attribute `units` but `tree`; and per field
//!   `vessels/<field>` (f32, `[T, n]`, chunks of a time), the concentration in each piece's lumen
//!   at each output time (mM), NaN until written.
//! - `totals/<name>`: time courses (f64) over `totals/time` (s), each with the attributes
//!   `units` and `description`; the attribute `names` of the group lists them but `time`.
//!
//! A field's levels at an output time come whole ([`Store::write_field_levels`]): made on the
//! device up to [`crate::partition::ALIGN_LEVELS`] and on the host past it from the means and
//! weights of that level ([`multiscale::levels_past`]), or on the host by
//! [`multiscale::levels_from`] (the transport on the CPU and [`Store::write_field`]). The chunks
//! are encoded on the threads of the rayon pool the writer is called in, and the store is the
//! same byte for byte on any number of them.

pub mod multiscale;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use contracts::{
    ContractError, GridMeta, INPUTS_DIR, ImageInfo, RuntimesRecord, VoxelOptions, VoxelResultMeta,
};
use rayon::prelude::*;
use serde_json::{Map, Value, json};
use vessels::TreeId;
use zarrs::array::codec::{ShardingCodecOptions, SubchunkWriteOrder, ZstdCodec};
use zarrs::array::{
    Array, ArrayBuilder, ArrayMetadataOptions, ArraySubset, CodecOptions, CodecSpecificOptions,
    data_type,
};
use zarrs::filesystem::FilesystemStore;
use zarrs::group::{Group, GroupBuilder};

use crate::{Grid, VesselGraph, VoxelError};
use contracts::CHUNK;

/// The name of the store in the output directory.
pub const RESULT_STORE: &str = "result.zarr";

/// The zstd level of every array.
const ZSTD_LEVEL: i32 = 3;

/// The rows of a chunk of the arrays of `vessels`.
const VESSEL_ROWS: u64 = 1 << 20;

/// The images of a run's store written at each output time and the first (finest) level each
/// is written from, `voxel.images` over the run's images ([`OutputPlan::new`]).
#[derive(Debug, Clone, PartialEq)]
pub struct OutputPlan {
    /// The images, as the store's attributes name them.
    images: Vec<String>,
    /// Per image, per output time, the first level written; `None`: not written.
    first: Vec<Vec<Option<usize>>>,
}

impl OutputPlan {
    /// The plan of `options.images` for the output times `times`, the images `images` (the
    /// store's: the fields, then the cells' `cells.<state>`, `mri` and `ct`) and an image of
    /// `levels` levels ([`contracts::level_dims`]): image `i` at output time `t` from the least
    /// `level` of the entries that hold both (an entry without `images` holds every image,
    /// without `times` every output time); no entry holds them, not written at `t`. Without
    /// entries every image at every output time from level 0. `mri` and `ct` from at most
    /// `mri_level` (`voxel.mri.level`) wherever they are written, so the MRI volume is there
    /// with every `mri` written.
    ///
    /// Errors: [`VoxelError::Contract`] naming `voxel.images[k]` for an image not among
    /// `images` (a `cells.<state>` of a state the cells do not store), a time not among
    /// `times` and a level of `levels` or above.
    pub fn new(
        options: &VoxelOptions,
        times: &[f64],
        images: &[String],
        levels: usize,
        mri_level: Option<u32>,
    ) -> Result<OutputPlan, VoxelError> {
        let invalid = |message: String| VoxelError::Contract(ContractError::Invalid(message));
        let every = if options.images.is_empty() {
            Some(0)
        } else {
            None
        };
        let mut first = vec![vec![every; times.len()]; images.len()];
        for (k, entry) in options.images.iter().enumerate() {
            let at = format!("voxel.images[{k}]");
            let level = entry.level as usize;
            if level >= levels {
                return Err(invalid(format!(
                    "{at}.level {level} is above the coarsest level {} of the grid",
                    levels - 1
                )));
            }
            let which: Vec<usize> = match &entry.images {
                None => (0..images.len()).collect(),
                Some(names) => (names.iter())
                    .map(|name| {
                        images.iter().position(|i| i == name).ok_or_else(|| {
                            invalid(format!(
                                "{at}.images: '{name}' is no image of the run, whose images \
                                 are [{}]",
                                images.join(", ")
                            ))
                        })
                    })
                    .collect::<Result<_, _>>()?,
            };
            let when: Vec<usize> = match &entry.times {
                None => (0..times.len()).collect(),
                Some(chosen) => (chosen.iter())
                    .map(|t| {
                        times.iter().position(|o| o == t).ok_or_else(|| {
                            invalid(format!(
                                "{at}.times: {t} is not one of the output times {times:?}"
                            ))
                        })
                    })
                    .collect::<Result<_, _>>()?,
            };
            for &i in &which {
                for &t in &when {
                    let now = &mut first[i][t];
                    *now = Some(now.map_or(level, |l| l.min(level)));
                }
            }
        }
        if let Some(m) = mri_level {
            for (name, of) in images.iter().zip(&mut first) {
                if name == "mri" || name == "ct" {
                    for at in of.iter_mut() {
                        *at = at.map(|l| l.min(m as usize));
                    }
                }
            }
        }
        Ok(OutputPlan {
            images: images.to_vec(),
            first,
        })
    }

    /// The first level of the image `image` written at the output time of index `time`;
    /// `None` where it is not written then (or the plan has no such image or time).
    pub fn first(&self, image: &str, time: usize) -> Option<usize> {
        let i = self.images.iter().position(|name| name == image)?;
        self.first[i].get(time).copied().flatten()
    }
}

/// A time course of the run: `totals/<name>`, a value per time of `totals/time`.
#[derive(Debug, Clone, PartialEq)]
pub struct Total {
    /// The name, a node of the store (no `/`); `time` is the times of the others.
    pub name: String,
    /// The units of the values.
    pub units: String,
    /// What the values are.
    pub description: String,
    /// The values, one per time.
    pub values: Vec<f64>,
}

/// The levels of one image, the arrays `<group>/<k>`.
#[derive(Debug)]
struct Image {
    /// The level arrays, finest first.
    levels: Vec<Array<FilesystemStore>>,
    /// The voxels along x, y and z of each level.
    dims: Vec<[usize; 3]>,
}

/// A field: its image and, per level, the range of each output time (`None` until written).
#[derive(Debug)]
struct Field {
    name: String,
    image: Image,
    ranges: Vec<Vec<Option<[f32; 2]>>>,
    written: Vec<bool>,
}

/// The writer of a `result/5` store ([`Store::create`]): its properties, fields, vessels and
/// totals are written by the calls of their names, and [`Store::finish`] checks that every
/// property its attributes name has been.
#[derive(Debug)]
pub struct Store {
    dir: PathBuf,
    storage: Arc<FilesystemStore>,
    grid: Grid,
    meta: VoxelResultMeta,
    fields: Vec<Field>,
    properties_written: Vec<bool>,
    /// The vessel pieces once the vessels are written, and per field the output times of its
    /// lumen concentrations written.
    vessels: Option<Vessels>,
    totals_written: bool,
}

/// The vessels of a store once written: the number of pieces and the lumen concentrations of
/// each field written per output time.
#[derive(Debug)]
struct Vessels {
    /// The pieces.
    nodes: usize,
    /// Per field (in the order of the attributes' fields), each output time written.
    written: Vec<Vec<bool>>,
}

/// The key of the root attributes before the rename to voxstrata.
const PRE_VOXSTRATA_KEY: &str = "slidesim"; // voxstrata-rename: keep

/// A [`VoxelError::Store`] of the node `path`.
fn error(path: &str, e: impl std::fmt::Display) -> VoxelError {
    VoxelError::Store(format!("{path}: {e}"))
}

impl Store {
    /// Makes the store `<out>/result.zarr` of `grid` with the root attributes `meta` (an earlier
    /// store there removed first, `out` created if missing): the groups `fields` with the levels
    /// of each field (all NaN) and its description of `fields` by its name as its attribute
    /// `voxstrata`, and `properties`, and each of `inputs`, a name and its bytes, as the file
    /// `inputs/<name>` (no directory `inputs` without them).
    ///
    /// Errors: [`VoxelError::Contract`] for attributes that are not those of `result/5`
    /// ([`VoxelResultMeta::check`]); [`VoxelError::Store`] for attributes of another grid than
    /// `grid`, naming both, for a field of the attributes without a description in `fields` or a
    /// description of no field of theirs, for an input whose name is no name of an input file
    /// ([`contracts::is_input_name`]) or that of another, and where the store cannot be written.
    pub fn create(
        out: &Path,
        grid: &Grid,
        meta: &VoxelResultMeta,
        inputs: &[(&str, &[u8])],
        fields: &BTreeMap<String, ImageInfo>,
    ) -> Result<Store, VoxelError> {
        meta.check()?;
        if let Some(name) = meta.fields.iter().find(|f| !fields.contains_key(*f)) {
            return Err(VoxelError::Store(format!(
                "the field '{name}' of the attributes has no description"
            )));
        }
        if let Some(name) = fields.keys().find(|f| !meta.fields.contains(f)) {
            return Err(VoxelError::Store(format!(
                "the description of '{name}' is of no field of the attributes {:?}",
                meta.fields
            )));
        }
        for (i, (name, _)) in inputs.iter().enumerate() {
            if !contracts::is_input_name(name) || inputs[..i].iter().any(|(other, _)| other == name)
            {
                return Err(VoxelError::Store(format!(
                    "the input '{name}' is no name of an input file in {INPUTS_DIR}/ (ASCII \
                     letters, digits, '.', '_' and '-', not starting with '.', not 'zarr.json'), \
                     or is named twice"
                )));
            }
        }
        let own = GridMeta {
            min_um: grid.min_um,
            voxel_um: grid.voxel_um,
            dims: grid.dims,
        };
        if meta.grid != own {
            return Err(VoxelError::Store(format!(
                "the attributes name the grid of min_um {:?}, voxel_um {} and dims {:?}, the \
                 store's grid has min_um {:?}, voxel_um {} and dims {:?}",
                meta.grid.min_um,
                meta.grid.voxel_um,
                meta.grid.dims,
                own.min_um,
                own.voxel_um,
                own.dims
            )));
        }
        let dir = out.join(RESULT_STORE);
        let shown = dir.display().to_string();
        if dir.is_dir() {
            std::fs::remove_dir_all(&dir)
        } else if dir.exists() {
            std::fs::remove_file(&dir)
        } else {
            Ok(())
        }
        .map_err(|e| error(&shown, format!("cannot remove the earlier store: {e}")))?;
        std::fs::create_dir_all(&dir).map_err(|e| error(&shown, e))?;
        let storage = Arc::new(FilesystemStore::new(&dir).map_err(|e| error(&shown, e))?);
        let mut store = Store {
            dir,
            storage,
            grid: *grid,
            meta: meta.clone(),
            fields: Vec::new(),
            properties_written: vec![false; meta.properties.len()],
            vessels: None,
            totals_written: false,
        };
        store.write_root()?;
        if !inputs.is_empty() {
            let dir = store.dir.join(INPUTS_DIR);
            std::fs::create_dir(&dir).map_err(|e| error(INPUTS_DIR, e))?;
            for (name, bytes) in inputs {
                let path = dir.join(name);
                std::fs::write(&path, bytes)
                    .map_err(|e| error(&format!("{INPUTS_DIR}/{name}"), e))?;
            }
        }
        store.group("/fields", Map::new())?;
        store.group("/properties", Map::new())?;
        for name in &meta.fields {
            let image = store.image(&format!("/fields/{name}"), name, true, &fields[name], None)?;
            let times = meta.times.len();
            let field = Field {
                name: name.clone(),
                ranges: vec![vec![None; times]; image.levels.len()],
                written: vec![false; times],
                image,
            };
            store.fields.push(field);
        }
        for f in 0..store.fields.len() {
            store.write_field_ranges(f)?;
        }
        Ok(store)
    }

    /// Writes the property `name` from its value per voxel `values` (in the order of
    /// [`Grid::index`], NaN where it has none), level 0 as given and each coarser level the mean
    /// of its blocks weighted by `weight` (a weight per voxel, finite and >= 0), or the plain
    /// mean without one, with its description `info` as its group's attribute `voxstrata`.
    ///
    /// Errors: [`VoxelError::Store`] for a property the attributes do not name or one written
    /// before, `values` or `weight` not of a value per voxel, a weight that is negative or not
    /// finite, and where the store cannot be written.
    pub fn write_property(
        &mut self,
        name: &str,
        info: &ImageInfo,
        values: &[f32],
        weight: Option<&[f32]>,
    ) -> Result<(), VoxelError> {
        self.write_property_tagged(name, info, values, weight, None)
    }

    /// Writes the property `name` of tags from its value per voxel `values` as
    /// [`Store::write_property`] writes a property without a weight, its group's attribute `tags`
    /// the tags' names: a voxel's value 0 is none, `k` the tag `tags[k - 1]`.
    ///
    /// Errors: those of [`Store::write_property`]; [`VoxelError::Store`] for no tags, and for a
    /// value of level 0 that is not one of `0..=tags.len()`.
    pub fn write_tags_property(
        &mut self,
        name: &str,
        info: &ImageInfo,
        values: &[f32],
        tags: &[String],
    ) -> Result<(), VoxelError> {
        let path = format!("/properties/{name}");
        if tags.is_empty() {
            return Err(error(&path, "a property of tags names at least one"));
        }
        if let Some(value) =
            (values.iter()).find(|&&v| !(v >= 0.0 && v <= tags.len() as f32 && v.fract() == 0.0))
        {
            return Err(error(
                &path,
                format!("a voxel's value {value} is no tag of {tags:?} and not 0"),
            ));
        }
        self.write_property_tagged(name, info, values, None, Some(tags))
    }

    /// [`Store::write_property`], the group's attribute `tags` the names `tags` where given.
    fn write_property_tagged(
        &mut self,
        name: &str,
        info: &ImageInfo,
        values: &[f32],
        weight: Option<&[f32]>,
        tags: Option<&[String]>,
    ) -> Result<(), VoxelError> {
        let path = format!("/properties/{name}");
        let Some(index) = self.meta.properties.iter().position(|p| p == name) else {
            return Err(VoxelError::Store(format!(
                "the property '{name}' is not one of the attributes' properties {:?}",
                self.meta.properties
            )));
        };
        if self.properties_written[index] {
            return Err(error(&path, "the property is written twice"));
        }
        self.check_values(&path, values, weight)?;
        let mut image = self.image(&path, name, false, info, tags)?;
        let coarse = multiscale::coarse_levels(&image.dims, values, weight, 1);
        let levels: Vec<&[f32]> = (std::iter::once(values))
            .chain(coarse.iter().map(Vec::as_slice))
            .collect();
        let ranges = store_levels(&image, None, 0, &levels, &path)?;
        for ((array, range), level) in image.levels.iter_mut().zip(ranges).zip(0..) {
            array
                .attributes_mut()
                .insert("range".into(), range_json(range));
            store_metadata(array).map_err(|e| error(&format!("{path}/{level}"), e))?;
        }
        self.properties_written[index] = true;
        Ok(())
    }

    /// Writes the field `name` at the output time `time_index` from its value per voxel
    /// `values`, as [`Store::write_property`] writes a property, and its range at that time:
    /// the levels from `first` to the coarsest (the coarse levels made from `values` all the
    /// same), through [`Store::write_field_levels`].
    ///
    /// Errors: those of [`Store::write_property`] (for a field) and of
    /// [`Store::write_field_levels`]; [`VoxelError::Store`] for a `first` past the coarsest
    /// level.
    pub fn write_field(
        &mut self,
        name: &str,
        time_index: usize,
        values: &[f32],
        weight: Option<&[f32]>,
        first: usize,
    ) -> Result<(), VoxelError> {
        let path = format!("/fields/{name}");
        self.check_values(&path, values, weight)?;
        let dims = contracts::level_dims(self.grid.dims);
        if first >= dims.len() {
            return Err(error(
                &path,
                format!(
                    "first level {first}, and the image has {} levels",
                    dims.len()
                ),
            ));
        }
        let written = multiscale::levels_from(&dims, values.to_vec(), weight, first);
        self.write_field_levels(name, time_index, &written, first)
    }

    /// Writes the field `name` at the output time `time_index` from its levels from `first` on,
    /// `levels[k - first]` the value of each voxel of level `k` ([`contracts::level_dims`], in
    /// the order of [`Grid::index`] over its dims, NaN where it has none), and its range at that
    /// time; the levels below `first` stay NaN at the time, their range `null`.
    ///
    /// Errors: [`VoxelError::Store`] for a field the attributes do not name, a time index past
    /// the attributes' times or written before, levels other than those from `first` to the
    /// coarsest or a level not of a value per voxel, and where the store cannot be written.
    pub fn write_field_levels(
        &mut self,
        name: &str,
        time_index: usize,
        levels: &[Vec<f32>],
        first: usize,
    ) -> Result<(), VoxelError> {
        let path = format!("/fields/{name}");
        let Some(f) = self.fields.iter().position(|field| field.name == name) else {
            return Err(VoxelError::Store(format!(
                "the field '{name}' is not one of the attributes' fields {:?}",
                self.meta.fields
            )));
        };
        let times = self.meta.times.len();
        if time_index >= times {
            return Err(error(
                &path,
                format!("time index {time_index}, and the attributes have {times} output times"),
            ));
        }
        let field = &mut self.fields[f];
        if field.written[time_index] {
            return Err(error(
                &path,
                format!("the time index {time_index} is written twice"),
            ));
        }
        let dims = &field.image.dims;
        if first + levels.len() != dims.len() {
            return Err(error(
                &path,
                format!(
                    "{} levels from level {first}, and the image has {} levels",
                    levels.len(),
                    dims.len()
                ),
            ));
        }
        for (k, level) in (first..).zip(levels) {
            let voxels: usize = dims[k].iter().product();
            if level.len() != voxels {
                return Err(error(
                    &format!("{path}/{k}"),
                    format!("{} values for {voxels} voxels", level.len()),
                ));
            }
        }
        let levels: Vec<&[f32]> = levels.iter().map(Vec::as_slice).collect();
        let ranges = store_levels(&field.image, Some(time_index), first, &levels, &path)?;
        for (level, range) in ranges.into_iter().enumerate() {
            field.ranges[level][time_index] = range;
        }
        field.written[time_index] = true;
        self.write_field_ranges(f)
    }

    /// Writes the vessel pieces of `graph`, each with its flow `flows` (um^3/s, a value per
    /// node), as `vessels/*`, and makes the array `vessels/<field>` of each field's lumen
    /// concentrations (all NaN until [`Store::write_vessel_field`]).
    ///
    /// Errors: [`VoxelError::Store`] for `flows` not of a value per node, vessels written
    /// before, and where the store cannot be written.
    pub fn write_vessels(&mut self, graph: &VesselGraph, flows: &[f64]) -> Result<(), VoxelError> {
        let n = graph.nodes.len();
        if flows.len() != n {
            return Err(VoxelError::Store(format!(
                "vessels: {} flows for the {n} nodes of the graph",
                flows.len()
            )));
        }
        if self.vessels.is_some() {
            return Err(error("/vessels", "the vessels are written twice"));
        }
        let mut trees: Vec<TreeId> = Vec::new();
        let tree: Vec<u8> = (graph.nodes.iter())
            .map(|node| {
                let at = trees
                    .iter()
                    .position(|&t| t == node.tree)
                    .unwrap_or_else(|| {
                        trees.push(node.tree);
                        trees.len() - 1
                    });
                at as u8
            })
            .collect();
        let letters: Vec<String> = trees.iter().map(|t| t.letter().to_string()).collect();
        let mut attributes = Map::new();
        attributes.insert("trees".into(), json!(letters));
        self.group("/vessels", attributes)?;
        let start: Vec<f64> = graph.nodes.iter().flat_map(|n| n.start_um).collect();
        let end: Vec<f64> = graph.nodes.iter().flat_map(|n| n.end_um).collect();
        let radius: Vec<f64> = graph.nodes.iter().map(|n| n.radius_um).collect();
        let rows = n as u64;
        let units = |units: &str| Some(json!({ "units": units }));
        self.rows("/vessels/start", &[rows, 3], &start, units("um"))?;
        self.rows("/vessels/end", &[rows, 3], &end, units("um"))?;
        self.rows("/vessels/radius", &[rows], &radius, units("um"))?;
        self.rows("/vessels/tree", &[rows], &tree, None)?;
        self.rows("/vessels/flow", &[rows], flows, units("um^3/s"))?;
        let times = self.meta.times.len() as u64;
        for field in &self.meta.fields {
            let path = format!("/vessels/{field}");
            let chunk = vec![1, rows.clamp(1, VESSEL_ROWS)];
            let mut builder = <f32 as Element>::builder(vec![times, rows], chunk);
            builder.bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(ZSTD_LEVEL, false))]);
            if let Some(Value::Object(attributes)) = units("mM") {
                builder.attributes(attributes);
            }
            builder.dimension_names(Some(["t", "piece"]));
            let array =
                (builder.build(self.storage.clone(), &path)).map_err(|e| error(&path, e))?;
            store_metadata(&array).map_err(|e| error(&path, e))?;
        }
        self.vessels = Some(Vessels {
            nodes: n,
            written: vec![vec![false; self.meta.times.len()]; self.meta.fields.len()],
        });
        Ok(())
    }

    /// Writes the concentration of the field `name` in the lumen of each vessel piece at the
    /// output time `time_index`, `values` in mM (a value per piece, in the order of the graph
    /// [`Store::write_vessels`] wrote), into `vessels/<name>`.
    ///
    /// Errors: [`VoxelError::Store`] before the vessels are written, for a field the attributes
    /// do not name, a time index past their times or written before, `values` not of a value
    /// per piece, and where the store cannot be written.
    pub fn write_vessel_field(
        &mut self,
        name: &str,
        time_index: usize,
        values: &[f32],
    ) -> Result<(), VoxelError> {
        let path = format!("/vessels/{name}");
        let Some(vessels) = &mut self.vessels else {
            return Err(error(&path, "the vessels are not written yet"));
        };
        let Some(f) = self.meta.fields.iter().position(|field| field == name) else {
            return Err(VoxelError::Store(format!(
                "the field '{name}' is not one of the attributes' fields {:?}",
                self.meta.fields
            )));
        };
        let times = self.meta.times.len();
        if time_index >= times {
            return Err(error(
                &path,
                format!("time index {time_index}, and the attributes have {times} output times"),
            ));
        }
        if vessels.written[f][time_index] {
            return Err(error(
                &path,
                format!("the time index {time_index} is written twice"),
            ));
        }
        if values.len() != vessels.nodes {
            return Err(error(
                &path,
                format!(
                    "{} values for the {} vessel pieces",
                    values.len(),
                    vessels.nodes
                ),
            ));
        }
        if !values.is_empty() {
            let array = Array::open(self.storage.clone(), &path).map_err(|e| error(&path, e))?;
            let t = time_index as u64;
            let subset = ArraySubset::new_with_ranges(&[t..t + 1, 0..values.len() as u64]);
            // stored when NaN too (the beads mode's lumen): a reader finds every written time
            let options = codec_options().with_store_empty_chunks(true);
            (array.store_array_subset_opt(&subset, values, &options))
                .map_err(|e| error(&path, e))?;
        }
        vessels.written[f][time_index] = true;
        Ok(())
    }

    /// Writes the time courses `totals`, one of them `time` (s) and each of the others a value
    /// per time, as `totals/*`.
    ///
    /// Errors: [`VoxelError::Store`] without a total `time`, for a total of another length than
    /// `time` or named twice or holding `/`, for totals written before, and where the store
    /// cannot be written.
    pub fn write_totals(&mut self, totals: &[Total]) -> Result<(), VoxelError> {
        let Some(time) = totals.iter().find(|t| t.name == "time") else {
            return Err(VoxelError::Store(
                "totals: no total 'time', the times of the others".into(),
            ));
        };
        let len = time.values.len();
        let mut names: Vec<&str> = Vec::new();
        for total in totals {
            if total.name.is_empty() || total.name.contains('/') {
                return Err(VoxelError::Store(format!(
                    "totals: '{}' is no name of a node of the store",
                    total.name
                )));
            }
            if total.values.len() != len {
                return Err(VoxelError::Store(format!(
                    "totals: '{}' has {} values for the {len} times",
                    total.name,
                    total.values.len()
                )));
            }
            if total.name != "time" {
                if names.contains(&total.name.as_str()) {
                    return Err(VoxelError::Store(format!(
                        "totals: '{}' is named twice",
                        total.name
                    )));
                }
                names.push(&total.name);
            }
        }
        if self.totals_written {
            return Err(error("/totals", "the totals are written twice"));
        }
        let mut attributes = Map::new();
        attributes.insert("names".into(), json!(names));
        self.group("/totals", attributes)?;
        for total in totals {
            let attributes = json!({"units": total.units, "description": total.description});
            let path = format!("/totals/{}", total.name);
            self.rows(&path, &[len as u64], &total.values, Some(attributes))?;
        }
        self.totals_written = true;
        Ok(())
    }

    /// Ends the writing.
    ///
    /// Errors: [`VoxelError::Store`] naming a property of the attributes not written, and an
    /// image group of the store without its description, the attribute `voxstrata` read back
    /// as a [`contracts::ImageInfo`].
    pub fn finish(self) -> Result<(), VoxelError> {
        self.check_written()
    }

    /// Ends the writing as [`Store::finish`] does, the run's record in the root attributes
    /// completed: its runtimes `runtimes` and its end, now, written there.
    ///
    /// Errors: those of [`Store::finish`]; [`VoxelError::Store`] for attributes without a record
    /// and where the root's attributes cannot be written.
    pub fn finish_with(mut self, runtimes: RuntimesRecord) -> Result<(), VoxelError> {
        self.check_written()?;
        let Some(record) = &mut self.meta.provenance else {
            return Err(VoxelError::Store(format!(
                "{}: the attributes hold no record of a run to finish",
                self.dir.display()
            )));
        };
        record.runtimes = Some(runtimes);
        record.run.ended_utc = Some(crate::provenance::now_utc());
        self.write_root()
    }

    /// Checks that every property of the attributes is written and that every image group of
    /// the store has its description, read back from the store.
    fn check_written(&self) -> Result<(), VoxelError> {
        if let Some(i) = self.properties_written.iter().position(|w| !w) {
            return Err(VoxelError::Store(format!(
                "{}: the property '{}' of the attributes is not written",
                self.dir.display(),
                self.meta.properties[i]
            )));
        }
        let fields = self.meta.fields.iter().map(|f| format!("/fields/{f}"));
        let properties = (self.meta.properties.iter()).map(|p| format!("/properties/{p}"));
        for path in fields.chain(properties) {
            let group = Group::open(self.storage.clone(), &path).map_err(|e| error(&path, e))?;
            let described = (group.attributes().get("voxstrata"))
                .map(|info| serde_json::from_value::<ImageInfo>(info.clone()));
            match described {
                Some(Ok(_)) => {}
                Some(Err(e)) => {
                    return Err(error(&path, format!("the image's description: {e}")));
                }
                None => return Err(error(&path, "the image has no description (voxstrata)")),
            }
        }
        Ok(())
    }

    /// The root attributes of the store `<out>/result.zarr`, read and checked
    /// ([`VoxelResultMeta::check`]).
    ///
    /// Errors: [`VoxelError::Store`] for a store that cannot be read, and for a root with the
    /// key of the attributes before the rename and none of `voxstrata`: it is refused
    /// with [`contracts::PRE_VOXSTRATA_REFUSED`]; [`VoxelError::Contract`] for attributes that
    /// are not those of `result/5`.
    pub fn read_meta(out: &Path) -> Result<VoxelResultMeta, VoxelError> {
        let dir = out.join(RESULT_STORE);
        let storage =
            Arc::new(FilesystemStore::new(&dir).map_err(|e| error(&dir.display().to_string(), e))?);
        let root = Group::open(storage, "/").map_err(|e| error(&dir.display().to_string(), e))?;
        let attributes = root.attributes();
        let Some(held) = attributes.get("voxstrata") else {
            let message = if attributes.contains_key(PRE_VOXSTRATA_KEY) {
                format!(
                    "the root attribute {PRE_VOXSTRATA_KEY}: {}",
                    contracts::PRE_VOXSTRATA_REFUSED
                )
            } else {
                "the root attributes hold no voxstrata".to_string()
            };
            return Err(error(&dir.display().to_string(), message));
        };
        let meta: VoxelResultMeta = serde_json::from_value(held.clone()).map_err(|e| {
            error(
                &dir.display().to_string(),
                format!("the root attributes: {e}"),
            )
        })?;
        meta.check()?;
        Ok(meta)
    }

    /// Writes the root group with the attributes `{"voxstrata": <meta>}`.
    fn write_root(&self) -> Result<(), VoxelError> {
        let mut root = Map::new();
        root.insert("voxstrata".into(), json!(self.meta));
        self.group("/", root)
    }

    /// Checks that `values` and `weight` have a value per voxel, and the weights are finite and
    /// >= 0.
    fn check_values(
        &self,
        path: &str,
        values: &[f32],
        weight: Option<&[f32]>,
    ) -> Result<(), VoxelError> {
        let n = self.grid.len();
        if values.len() != n {
            return Err(error(
                path,
                format!("{} values for {n} voxels", values.len()),
            ));
        }
        if let Some(weight) = weight {
            if weight.len() != n {
                return Err(error(
                    path,
                    format!("{} weights for {n} voxels", weight.len()),
                ));
            }
            if let Some(i) = weight.iter().position(|w| !(w.is_finite() && *w >= 0.0)) {
                return Err(error(
                    path,
                    format!(
                        "the weight {} of voxel {:?} is not finite and >= 0",
                        weight[i],
                        self.grid.ijk(i)
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Writes the group `path` with the attributes `attributes`.
    fn group(&self, path: &str, attributes: Map<String, Value>) -> Result<(), VoxelError> {
        let mut group =
            (GroupBuilder::new().build(self.storage.clone(), path)).map_err(|e| error(path, e))?;
        *group.attributes_mut() = attributes;
        group.store_metadata().map_err(|e| error(path, e))
    }

    /// Makes the multiscale image group `path` named `name` with its description `info` (the
    /// attribute `voxstrata`) and the arrays of its levels, with the time axis of the output times
    /// for a field (`time`).
    fn image(
        &self,
        path: &str,
        name: &str,
        time: bool,
        info: &ImageInfo,
        tags: Option<&[String]>,
    ) -> Result<Image, VoxelError> {
        let dims = contracts::level_dims(self.grid.dims);
        let space = [("z", 2), ("y", 1), ("x", 0)];
        let mut axes = Vec::new();
        let seconds = time_axis(&self.meta.times);
        if time {
            // An axis of the output times' indices has no unit (OME-NGFF 0.5 makes it optional),
            // so a viewer does not show the indices as seconds.
            axes.push(match seconds {
                Some(_) => json!({"name": "t", "type": "time", "unit": "second"}),
                None => json!({"name": "t", "type": "time"}),
            });
        }
        for (axis, _) in space {
            axes.push(json!({"name": axis, "type": "space", "unit": "micrometer"}));
        }
        let datasets: Vec<Value> = (0..dims.len())
            .map(|k| {
                let s = self.grid.voxel_um * f64::from(1u32 << k);
                let mut scale = Vec::new();
                let mut translation = Vec::new();
                if time {
                    let (step, first) = seconds.unwrap_or((1.0, 0.0));
                    scale.push(step);
                    translation.push(first);
                }
                for (_, a) in space {
                    scale.push(s);
                    translation.push(self.grid.min_um[a] + s / 2.0);
                }
                json!({
                    "path": k.to_string(),
                    "coordinateTransformations": [
                        {"type": "scale", "scale": scale},
                        {"type": "translation", "translation": translation},
                    ],
                })
            })
            .collect();
        let mut attributes = Map::new();
        attributes.insert(
            "ome".into(),
            json!({"version": "0.5", "multiscales": [{
                "name": name,
                "axes": axes,
                "datasets": datasets,
            }]}),
        );
        attributes.insert("voxstrata".into(), json!(info));
        if let Some(tags) = tags {
            attributes.insert("tags".into(), json!(tags));
        }
        self.group(path, attributes)?;

        let times = self.meta.times.len() as u64;
        // The chunks of a shard in C order: by default zarrs places them in the order their
        // encoding ends, which depends on the threads.
        let subchunks_in_order = CodecSpecificOptions::default().with_option(
            ShardingCodecOptions::default().with_subchunk_write_order(SubchunkWriteOrder::C),
        );
        let levels = (dims.iter().enumerate())
            .map(|(k, &[nx, ny, nz])| {
                let level = format!("{path}/{k}");
                let mut shape = vec![nz as u64, ny as u64, nx as u64];
                let [sx, sy, sz] = multiscale::shard_dims([nx, ny, nz]);
                let mut shard = vec![sz as u64, sy as u64, sx as u64];
                let mut chunk = vec![CHUNK as u64; 3];
                let mut names = vec!["z", "y", "x"];
                if time {
                    shape.insert(0, times);
                    shard.insert(0, 1);
                    chunk.insert(0, 1);
                    names.insert(0, "t");
                }
                let array = ArrayBuilder::new(shape, shard, data_type::float32(), f32::NAN)
                    .subchunk_shape(chunk)
                    .bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(ZSTD_LEVEL, false))])
                    .dimension_names(Some(names))
                    .codec_specific_options(subchunks_in_order.clone())
                    .build(self.storage.clone(), &level)
                    .map_err(|e| error(&level, e))?;
                store_metadata(&array).map_err(|e| error(&level, e))?;
                Ok(array)
            })
            .collect::<Result<_, VoxelError>>()?;
        Ok(Image { levels, dims })
    }

    /// Writes the attribute `range` of each level of the field `f`: its range per output time.
    fn write_field_ranges(&mut self, f: usize) -> Result<(), VoxelError> {
        let field = &mut self.fields[f];
        for (array, ranges) in field.image.levels.iter_mut().zip(&field.ranges) {
            let ranges: Vec<Value> = ranges.iter().map(|&r| range_json(r)).collect();
            array.attributes_mut().insert("range".into(), json!(ranges));
            store_metadata(array).map_err(|e| error(array.path().as_str(), e))?;
        }
        Ok(())
    }

    /// Writes the array `path` of the rows `values` of shape `shape` (`[n]` or `[n, m]`), f64 or
    /// u8, in chunks of [`VESSEL_ROWS`] rows, every chunk stored (one of the fill value alone too),
    /// with the attributes `attributes` (an object).
    fn rows<T: Element>(
        &self,
        path: &str,
        shape: &[u64],
        values: &[T],
        attributes: Option<Value>,
    ) -> Result<(), VoxelError> {
        let mut chunk = shape.to_vec();
        chunk[0] = chunk[0].clamp(1, VESSEL_ROWS);
        let mut builder = T::builder(shape.to_vec(), chunk);
        builder.bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(ZSTD_LEVEL, false))]);
        if let Some(Value::Object(attributes)) = attributes {
            builder.attributes(attributes);
        }
        let array = (builder.build(self.storage.clone(), path)).map_err(|e| error(path, e))?;
        store_metadata(&array).map_err(|e| error(path, e))?;
        if !values.is_empty() {
            // every chunk stored, of the fill value too: the rows are small, and a reader over
            // HTTP (the viewer) so finds every chunk it asks for, never a 404 for a NaN course
            let subset = array.subset_all();
            let options = codec_options().with_store_empty_chunks(true);
            (array.store_array_subset_opt(&subset, values, &options))
                .map_err(|e| error(path, e))?;
        }
        Ok(())
    }
}

/// An element of the arrays of `vessels` and `totals`: its data type and fill value.
trait Element: zarrs::array::Element + Copy {
    /// A builder of an array of the element of shape `shape` and chunks `chunk`.
    fn builder(shape: Vec<u64>, chunk: Vec<u64>) -> ArrayBuilder;
}

impl Element for f32 {
    fn builder(shape: Vec<u64>, chunk: Vec<u64>) -> ArrayBuilder {
        ArrayBuilder::new(shape, chunk, data_type::float32(), f32::NAN)
    }
}

impl Element for f64 {
    fn builder(shape: Vec<u64>, chunk: Vec<u64>) -> ArrayBuilder {
        ArrayBuilder::new(shape, chunk, data_type::float64(), f64::NAN)
    }
}

impl Element for u8 {
    fn builder(shape: Vec<u64>, chunk: Vec<u64>) -> ArrayBuilder {
        ArrayBuilder::new(shape, chunk, data_type::uint8(), 0u8)
    }
}

/// The options of the codecs: as many chunks at once as the rayon pool it is called in has
/// threads; chunks of the fill value alone are not stored.
fn codec_options() -> CodecOptions {
    CodecOptions::default()
        .with_store_empty_chunks(false)
        .with_concurrent_target(rayon::current_num_threads())
}

/// Writes the metadata of `array`, without the attribute `_zarrs` that zarrs adds by default:
/// its version would make the bytes of a store depend on the writer's build.
fn store_metadata(array: &Array<FilesystemStore>) -> Result<(), zarrs::storage::StorageError> {
    let options = ArrayMetadataOptions::default().with_include_zarrs_metadata(false);
    array.store_metadata_opt(&options)
}

/// The scale and the translation of the time axis in seconds of a field of the output times
/// `times`: the step and the first time where the times are uniform (equal steps to a relative
/// 1e-9, the rounding of their decimal digits); one output time, scale 1 and its time. `None`
/// where they are not uniform or there are none: the axis is then the index of the output time
/// (scale 1, translation 0, no unit), whose time is the attribute `times` of the root.
fn time_axis(times: &[f64]) -> Option<(f64, f64)> {
    match times {
        [] => None,
        [t0] => Some((1.0, *t0)),
        [t0, .., last] => {
            let step = (last - t0) / (times.len() - 1) as f64;
            let uniform = (times.windows(2)).all(|w| ((w[1] - w[0]) - step).abs() <= 1e-9 * step);
            uniform.then_some((step, *t0))
        }
    }
}

/// A range as JSON: `[min, max]`, or `null` for none.
fn range_json(range: Option<[f32; 2]>) -> Value {
    range.map_or(Value::Null, |[lo, hi]| {
        json!([f64::from(lo), f64::from(hi)])
    })
}

/// Writes the levels of `image` from `first` on (at the output time `time`, for a field),
/// `levels[k - first]` level `k`; the range of each level, `None` for a level not written.
fn store_levels(
    image: &Image,
    time: Option<usize>,
    first: usize,
    levels: &[&[f32]],
    path: &str,
) -> Result<Vec<Option<[f32; 2]>>, VoxelError> {
    let mut ranges = vec![None; first];
    for (k, level) in (first..).zip(levels) {
        store_shards(&image.levels[k], image.dims[k], time, level)
            .map_err(|e| error(&format!("{path}/{k}"), e))?;
        ranges.push(multiscale::range(level));
    }
    Ok(ranges)
}

/// Writes `values`, a level of `dims` voxels in the order of [`Grid::index`], into `array` (at
/// the output time `time`, for a field): each shard's values copied out and encoded on its own,
/// the shards on the threads of the rayon pool, the threads left over on their chunks. The
/// bytes are those of a write of the whole subset, which took 0.94 s for a level of 2e8
/// voxels on 32 threads where this takes 0.55 s, the copies and the encodings of the shards
/// then running one after the other.
fn store_shards(
    array: &Array<FilesystemStore>,
    [nx, ny, nz]: [usize; 3],
    time: Option<usize>,
    values: &[f32],
) -> Result<(), zarrs::array::ArrayError> {
    let [sx, sy, sz] = multiscale::shard_dims([nx, ny, nz]);
    let shards: Vec<[usize; 3]> = (0..nz.div_ceil(sz))
        .flat_map(|k| {
            (0..ny.div_ceil(sy)).flat_map(move |j| (0..nx.div_ceil(sx)).map(move |i| [i, j, k]))
        })
        .collect();
    let threads = rayon::current_num_threads();
    let options = codec_options().with_concurrent_target(threads.div_ceil(shards.len()).max(1));
    shards.par_iter().try_for_each(|&[i, j, k]| {
        let mut shard = vec![f32::NAN; sx * sy * sz];
        let (x0, y0, z0) = (i * sx, j * sy, k * sz);
        let w = sx.min(nx - x0);
        for z in 0..sz.min(nz - z0) {
            for y in 0..sy.min(ny - y0) {
                let from = ((z0 + z) * ny + y0 + y) * nx + x0;
                shard[(z * sy + y) * sx..][..w].copy_from_slice(&values[from..from + w]);
            }
        }
        let mut indices = vec![k as u64, j as u64, i as u64];
        if let Some(t) = time {
            indices.insert(0, t as u64);
        }
        array.store_chunk_opt(&indices, shard.as_slice(), &options)
    })
}
