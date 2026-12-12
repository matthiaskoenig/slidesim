//! `result/5`: the store `result.zarr` of a run of the voxel engine, OME-Zarr 0.5 multiscale
//! images of the voxel grid on Zarr v3.
//!
//! Its root attributes are `{"voxstrata": <VoxelResultMeta>}`. `docs/contracts.md` has the layout
//! of the store: the images `fields/<name>` (`t, z, y, x`) and `properties/<name>` (`z, y, x`),
//! each a pyramid of float32 levels in shards of 4 x 4 x 4 chunks of 64^3 voxels, the vessel pieces
//! `vessels/*` and the time courses `totals/*`.

use std::collections::{BTreeMap, HashSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{ContractError, DeviceChoice, PRE_VOXSTRATA_REFUSED, Precision, VoxelDevice};

/// The contract of the store, the value of [`VoxelResultMeta::contract`].
pub const RESULT_VOXEL_CONTRACT: &str = "result/5";

/// The contract before the rename to voxstrata, refused with [`PRE_VOXSTRATA_REFUSED`].
const RESULT_VOXEL_CONTRACT_3: &str = "result/3"; // voxstrata-rename: keep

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

/// The root attributes of a `result/5` store, under the key `voxstrata`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelResultMeta {
    /// The contract, exactly `result/5`.
    #[schemars(extend("const" = "result/5"))]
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
    /// What the run was made of and on: the record of the run. Absent (`None`) where the writer
    /// keeps no record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Provenance>,
}

impl VoxelResultMeta {
    /// Whether the attributes are those of a `result/5` store: the contract, a grid of positive
    /// voxel size and dims and a finite corner, finite output times strictly increasing, and the
    /// names of the fields and of the properties each unique among them, none empty and none
    /// holding `/` (a name is a node of the store), no field named as an array of the vessel
    /// pieces (`start`, `end`, `radius`, `tree`, `flow`), beside which `vessels/<field>` holds
    /// its lumen concentrations, an `mri_level` exactly beside the image `mri`, at most the
    /// coarsest level of the grid, and in a record (`provenance`) input files named by file names
    /// ([`is_file_name`]), each with a SHA-256 of 64 lowercase hex digits and, where it is
    /// stored, the path of its copy, `inputs/<name>`, `<name>` as [`is_input_name`] says.
    ///
    /// Errors: [`ContractError::UnsupportedVersion`] for another contract,
    /// [`ContractError::Invalid`] naming what is wrong otherwise.
    pub fn check(&self) -> Result<(), ContractError> {
        if self.contract == RESULT_VOXEL_CONTRACT_3 {
            return Err(ContractError::Invalid(format!(
                "{RESULT_VOXEL_CONTRACT_3}: {PRE_VOXSTRATA_REFUSED}"
            )));
        }
        if self.contract != RESULT_VOXEL_CONTRACT {
            return Err(ContractError::UnsupportedVersion {
                found: self.contract.clone(),
                expected: RESULT_VOXEL_CONTRACT,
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
        if let Some(provenance) = &self.provenance {
            let SimulationRecord {
                study,
                scene,
                vessels,
                cell_model,
            } = &provenance.simulation;
            let files = [("study", Some(study)), ("scene", Some(scene))]
                .into_iter()
                .chain([
                    ("vessels", vessels.as_ref()),
                    ("cell_model", cell_model.as_ref()),
                ]);
            for (what, file) in files {
                if let Some(file) = file {
                    check_input(what, file)?;
                }
            }
        }
        Ok(())
    }
}

/// The directory of a `result/5` store the copies of a run's input files lie in.
pub const INPUTS_DIR: &str = "inputs";

/// Whether `name` is the name of an input file in [`INPUTS_DIR`] of a store: a plain file name of
/// ASCII letters, digits, `.`, `_` and `-`, not starting with `.` (no hidden file, no `.` or
/// `..`) and not `zarr.json`, the name of a node's metadata in a Zarr store.
pub fn is_input_name(name: &str) -> bool {
    let plain = |c: char| c.is_ascii_alphanumeric() || ['.', '_', '-'].contains(&c);
    !name.is_empty() && !name.starts_with('.') && name.chars().all(plain) && name != "zarr.json"
}

/// Whether `name` is the name of a file as a user may give it: not empty, not `.` or `..`, and
/// without `/` or a NUL. A record names its input files so, by the names they have; their copies
/// in [`INPUTS_DIR`] have names of their own ([`is_input_name`]).
pub fn is_file_name(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\0'])
}

/// Checks the input file `what` of a record: a file name ([`is_file_name`]), a SHA-256 of 64
/// lowercase hex digits, and a copy, where it is stored, in [`INPUTS_DIR`] by the name of an
/// input file ([`is_input_name`]).
fn check_input(what: &str, file: &InputFile) -> Result<(), ContractError> {
    let InputFile {
        name,
        sha256,
        stored,
        ..
    } = file;
    if !is_file_name(name) {
        return Err(invalid(format!(
            "provenance.simulation.{what}.name: '{name}' is no file name (not empty, not '.' or \
             '..', without '/' or a NUL)"
        )));
    }
    let hex = |c: char| c.is_ascii_digit() || ('a'..='f').contains(&c);
    if !(sha256.len() == 64 && sha256.chars().all(hex)) {
        return Err(invalid(format!(
            "provenance.simulation.{what}.sha256: '{sha256}' is no SHA-256 of 64 lowercase hex \
             digits"
        )));
    }
    if let Some(stored) = stored {
        let in_inputs = (stored.strip_prefix(INPUTS_DIR))
            .and_then(|rest| rest.strip_prefix('/'))
            .is_some_and(is_input_name);
        if !in_inputs {
            return Err(invalid(format!(
                "provenance.simulation.{what}.stored: '{stored}' is no path {INPUTS_DIR}/<name> \
                 of a name of an input file"
            )));
        }
    }
    Ok(())
}

/// The arrays of the vessel pieces in `vessels` of a `result/5` store, which no field may be
/// named as: a field's lumen concentrations are `vessels/<field>` beside them. [`VoxelResultMeta`]
/// refuses such a field, and so does [`crate::check_voxels`], before a run reads the vessel set
/// or touches its outputs.
pub const VESSEL_ARRAYS: [&str; 5] = ["start", "end", "radius", "tree", "flow"];

fn invalid(message: String) -> ContractError {
    ContractError::Invalid(format!("result/5 attributes: {message}"))
}

/// The JSON schema of [`VoxelResultMeta`], the attributes under the root key `voxstrata`.
pub fn schema_result_voxel() -> serde_json::Value {
    serde_json::to_value(schemars::schema_for!(VoxelResultMeta)).expect("schema is JSON")
}

/// The JSON schema of [`ImageInfo`], the attribute `voxstrata` of each image group of the store.
pub fn schema_image_info() -> serde_json::Value {
    serde_json::to_value(schemars::schema_for!(ImageInfo)).expect("schema is JSON")
}

/// The record of a run: its inputs, the engine, the grid and the composition of the tissue, the
/// settings, the run itself, the runtimes and the machine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    /// The input files of the simulation.
    pub simulation: SimulationRecord,
    /// The engine that ran it.
    pub engine: EngineRecord,
    /// The voxel grid and its levels.
    pub voxels: VoxelsRecord,
    /// What the grid is made of.
    pub composition: CompositionRecord,
    /// The study as the run loaded it, written back by its contract (which leaves out what it
    /// writes no default of), its paths cut to their file names; what the run resolved beyond it
    /// is in `run` and in the images' descriptions. A JSON object.
    pub settings: serde_json::Value,
    /// The run itself: when, how started and with how many threads.
    pub run: RunRecord,
    /// The time and memory the run took; `None` while the run has not ended.
    pub runtimes: Option<RuntimesRecord>,
    /// The machine the run was on.
    pub infrastructure: InfrastructureRecord,
}

/// The input files of a simulation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulationRecord {
    /// The study file.
    pub study: InputFile,
    /// The scene file.
    pub scene: InputFile,
    /// The vessel network file; `null` for a scene without one (ideal lobules).
    pub vessels: Option<InputFile>,
    /// The cell model file; `None` without cells.
    pub cell_model: Option<InputFile>,
}

/// One input file of a run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InputFile {
    /// The file name, without its directory.
    pub name: String,
    /// The SHA-256 of the content, 64 lowercase hex digits.
    pub sha256: String,
    /// The size in bytes.
    pub bytes: u64,
    /// The path of the stored copy under `inputs/` of the store; `None` where it is not stored.
    pub stored: Option<String>,
}

/// The engine that made a run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EngineRecord {
    /// The version of the engine.
    pub version: String,
    /// The git commit it was built from; `None` where unknown.
    pub commit: Option<String>,
    /// Whether the working tree had changes beyond the commit; `None` where unknown.
    pub dirty: Option<bool>,
    /// The build profile, such as `release`.
    pub profile: String,
    /// The version of the Rust compiler.
    pub rustc: String,
    /// Whether the engine was built with CUDA.
    pub cuda: bool,
}

/// The voxel grid of a run and its levels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoxelsRecord {
    /// The lower corner of the grid's box in um, x, y and z.
    pub min_um: [f64; 3],
    /// The edge of a voxel in um.
    pub voxel_um: f64,
    /// The voxels along x, y and z.
    pub dims: [usize; 3],
    /// The voxels along x, y and z of each level of the pyramid, level 0 first.
    pub levels: Vec<[usize; 3]>,
    /// The number of voxels of level 0.
    pub voxels: u64,
}

/// What the grid is made of.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompositionRecord {
    /// The number of voxels with tissue: a tissue fraction above 0, outside the beads.
    pub tissue_voxels: u64,
    /// The volume of the tissue in um^3: the tissue fraction times the voxel's volume, summed
    /// over the voxels with tissue.
    pub tissue_um3: f64,
    /// The volume of the blood in um^3: the tissue's times the porosity of the study's first
    /// field of the blood phase; 0 without one.
    pub blood_um3: f64,
    /// The volume of the bile in um^3, the tissue's times the bile's fraction; `None` without
    /// bile.
    pub bile_um3: Option<f64>,
    /// The lumen volume in um^3 of each vessel tree the run simulates, by the letter of the tree:
    /// the volumes of its pieces whose midpoint lies in the grid. Empty with beads, which do not
    /// simulate the trees.
    pub lumen_um3: BTreeMap<String, f64>,
    /// The number of vessel pieces of each tree the run simulates, by the letter of the tree;
    /// empty with beads.
    pub pieces: BTreeMap<String, u64>,
    /// The number of terminals of each tree the run simulates, by the letter of the tree; empty
    /// with beads.
    pub terminals: BTreeMap<String, u64>,
    /// The number of roots of each tree the run simulates, by the letter of the tree; empty with
    /// beads.
    pub roots: BTreeMap<String, u64>,
    /// The number of voxels held at a tag's pressure: in the beads of the terminals, or in a
    /// lobule's veins; 0 with trees.
    pub held_voxels: u64,
    /// The number of voxels that secrete into the bile; `None` without bile.
    pub secreting_voxels: Option<u64>,
}

/// The run itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RunRecord {
    /// When the run started, UTC, RFC 3339.
    pub started_utc: String,
    /// When the run ended, UTC, RFC 3339; `None` while it has not ended.
    pub ended_utc: Option<String>,
    /// The command line, the program first.
    pub command: Vec<String>,
    /// The number of threads of one process.
    pub threads: usize,
    /// The number of MPI ranks.
    pub ranks: usize,
    /// The device asked for, `auto` by default.
    pub device_requested: DeviceChoice,
    /// The device the run computed on: with `auto`, CUDA where a device opened, else the CPU.
    pub device_used: VoxelDevice,
    /// The precision the study asks for (`voxel.precision`).
    pub precision_requested: Precision,
    /// The precision the run computed in: always `double` on the CPU, the study's on a GPU.
    pub precision_used: Precision,
}

/// The time and memory of a run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RuntimesRecord {
    /// The wall-clock time of each phase of the run in s, by the name of the phase.
    pub phases: BTreeMap<String, f64>,
    /// The wall-clock time of each field.
    pub fields: Vec<FieldRuntime>,
    /// The peak memory of the host in bytes; `None` where not measured.
    pub host_peak_bytes: Option<u64>,
    /// The peak memory of each device in bytes, by device index; empty without devices.
    pub device_peak_bytes: Vec<u64>,
}

/// The wall-clock time of one field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FieldRuntime {
    /// The name of the field.
    pub field: String,
    /// The time to plan the field in s.
    pub plan_s: f64,
    /// The time of its steps in s.
    pub steps_s: f64,
    /// The time to write its output in s.
    pub output_s: f64,
}

/// The machine of a run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InfrastructureRecord {
    /// The host name.
    pub host: String,
    /// The operating system.
    pub os: String,
    /// The kernel version.
    pub kernel: String,
    /// The CPU model.
    pub cpu: String,
    /// The host's logical CPUs, all of them, not only those the run used: the threads the run
    /// uses are in its run record.
    pub cores: usize,
    /// The memory of the host in bytes.
    pub memory_bytes: u64,
    /// The CUDA devices the run used, none on the CPU (not every GPU of the host).
    pub devices: Vec<DeviceRecord>,
}

/// One GPU.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DeviceRecord {
    /// The index of the device in the run's process: its ordinal among the devices
    /// `CUDA_VISIBLE_DEVICES` shows, not the physical card (`pci_bus_id` and `uuid` name that).
    pub index: usize,
    /// The name of the device.
    pub name: String,
    /// The compute capability, major then minor.
    pub compute_capability: [i32; 2],
    /// The memory of the device in bytes.
    pub memory_bytes: u64,
    /// The driver version.
    pub driver: String,
    /// The version of the CUDA runtime (`libcudart`) the system offers, which the engine does not
    /// use for its kernels: NVRTC compiles them (`nvrtc`); `None` where no `libcudart` loads.
    pub cuda_runtime: Option<String>,
    /// The version of NVRTC, which compiles the engine's kernels; `None` where unknown.
    pub nvrtc: Option<String>,
    /// The PCI bus id of the card, `domain:bus:device.function` in hex as the driver gives it
    /// (`0000:41:00.0`): the physical card, whatever ordinal `CUDA_VISIBLE_DEVICES` gives it;
    /// `None` where the driver cannot tell it.
    pub pci_bus_id: Option<String>,
    /// The UUID of the card as `nvidia-smi` names it, `GPU-` and its 16 bytes in hex grouped
    /// 4-2-2-2-6; `None` where the driver cannot tell it.
    pub uuid: Option<String>,
}

/// What an image of the store shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ImageKind {
    /// A concentration field of the study.
    Field,
    /// A state of the cell model.
    CellState,
    /// A quantity derived for an imaging protocol, such as MRI or CT.
    Observation,
    /// A property of the tissue, fixed over the run.
    Property,
}

/// The description of one image of the store.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImageInfo {
    /// The name to show, in plain English.
    pub long_name: String,
    /// The units of the values, such as `mM`; empty for a unitless quantity.
    pub units: String,
    /// What the image is.
    pub kind: ImageKind,
    /// What the image shows, in a sentence or two.
    pub description: String,
    /// How its values come about.
    pub derivation: Derivation,
}

/// How the values of an image come about.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Derivation {
    /// The method, in a sentence.
    pub method: String,
    /// The quantities it takes.
    pub inputs: Vec<DerivationInput>,
    /// The parameters it uses.
    pub parameters: Vec<Parameter>,
    /// The level of the pyramid the values are made at; `None` where they are made at level 0.
    pub level: Option<u32>,
}

/// One input of a derivation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DerivationInput {
    /// The name of the quantity, such as a field or a property.
    pub name: String,
    /// The compartment it is read in, such as `blood`; `None` where it has none.
    pub compartment: Option<String>,
    /// What the quantity does in the derivation, such as `numerator` or `weight`.
    pub role: String,
}

/// A parameter of a derivation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Parameter {
    /// The name of the parameter.
    pub name: String,
    /// Its value, in `units`.
    pub value: f64,
    /// Its units; empty for a unitless value.
    pub units: String,
    /// Where the value comes from; `None` where it is a choice of the model.
    pub source: Option<Source>,
}

/// The source of a value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Source {
    /// The citation.
    pub citation: String,
    /// The DOI; `None` where it has none.
    pub doi: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta() -> VoxelResultMeta {
        VoxelResultMeta {
            contract: RESULT_VOXEL_CONTRACT.into(),
            grid: GridMeta {
                min_um: [0.0, -1.0, 2.0],
                voxel_um: 10.0,
                dims: [3, 4, 5],
            },
            times: vec![0.0, 1.0],
            fields: vec!["ged".into()],
            properties: vec!["pressure".into(), "tissue_fraction".into()],
            provenance: None,
            mri_level: None,
        }
    }

    /// A change of the attributes.
    type Change = fn(&mut VoxelResultMeta);

    #[test]
    fn attributes_of_another_contract_or_with_bad_values_are_refused() {
        meta().check().unwrap();
        let cases: [(&str, Change); 8] = [
            ("result/4", |m| m.contract = "result/4".into()),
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

    /// The attributes of [`meta`] with a record whose input files are `study.json`, stored, and
    /// `scene.json`, `set` and `model.xml`, not.
    fn recorded() -> VoxelResultMeta {
        let file = |name: &str, stored: Option<&str>| InputFile {
            name: name.into(),
            sha256: "0123456789abcdef".repeat(4),
            bytes: 10,
            stored: stored.map(String::from),
        };
        let provenance = Provenance {
            simulation: SimulationRecord {
                study: file("study.json", Some("inputs/study.json")),
                scene: file("scene.json", None),
                vessels: Some(file("set", None)),
                cell_model: Some(file("model.xml", None)),
            },
            engine: EngineRecord {
                version: "0.1.0".into(),
                commit: None,
                dirty: None,
                profile: "debug".into(),
                rustc: "rustc 1.90.0".into(),
                cuda: true,
            },
            voxels: VoxelsRecord {
                min_um: [0.0, -1.0, 2.0],
                voxel_um: 10.0,
                dims: [3, 4, 5],
                levels: vec![[3, 4, 5]],
                voxels: 60,
            },
            composition: CompositionRecord {
                tissue_voxels: 60,
                tissue_um3: 6e4,
                blood_um3: 6e3,
                bile_um3: None,
                lumen_um3: BTreeMap::new(),
                pieces: BTreeMap::new(),
                terminals: BTreeMap::new(),
                roots: BTreeMap::new(),
                held_voxels: 0,
                secreting_voxels: None,
            },
            settings: serde_json::json!({}),
            run: RunRecord {
                started_utc: "2026-12-09T10:00:00Z".into(),
                ended_utc: None,
                command: Vec::new(),
                threads: 1,
                ranks: 1,
                device_requested: DeviceChoice::Cpu,
                device_used: VoxelDevice::Cpu,
                precision_requested: Precision::Single,
                precision_used: Precision::Double,
            },
            runtimes: None,
            infrastructure: InfrastructureRecord {
                host: "host".into(),
                os: "Linux".into(),
                kernel: "7.0.0".into(),
                cpu: "CPU".into(),
                cores: 1,
                memory_bytes: 1,
                devices: Vec::new(),
            },
        };
        VoxelResultMeta {
            provenance: Some(provenance),
            ..meta()
        }
    }

    #[test]
    fn an_input_name_is_a_plain_file_name_of_a_few_characters() {
        for name in [
            "study.json",
            "vessels_10-ged.scene.json",
            "Rectangle_quad_10",
            "a",
        ] {
            assert!(is_input_name(name), "{name}");
        }
        for name in [
            "",
            ".",
            "..",
            ".x",
            "a b",
            "a/b",
            "zarr.json",
            "\u{e9}.json",
            "a:b",
        ] {
            assert!(!is_input_name(name), "{name}");
        }
    }

    /// A change of the record's input files.
    type FileChange = fn(&mut SimulationRecord);

    #[test]
    fn a_record_names_its_inputs_by_the_names_they_have() {
        // A name a user gives, with spaces, letters beyond ASCII or a leading dot, is a file name;
        // its copy has a plain name of its own.
        let mut m = recorded();
        let simulation = &mut m.provenance.as_mut().unwrap().simulation;
        simulation.study.name = "my plain.study.json".into();
        simulation.scene.name = ".scene (v2).json".into();
        simulation.vessels.as_mut().unwrap().name = "Leber_\u{fc} set 10".into();
        simulation.cell_model.as_mut().unwrap().name = "zarr.json".into();
        m.check().unwrap();
        for name in ["", ".", "..", "a/b", "a\0b"] {
            assert!(!is_file_name(name), "{name:?}");
        }
    }

    #[test]
    fn a_record_s_input_files_need_plain_names_digests_and_copies_under_inputs() {
        recorded().check().unwrap();
        let cases: [(&str, FileChange); 14] = [
            ("study.sha256", |s| s.study.sha256.truncate(63)),
            ("scene.sha256", |s| s.scene.sha256 = "0A".repeat(32)),
            ("vessels.sha256", |s| {
                s.vessels.as_mut().unwrap().sha256 = "g".repeat(64)
            }),
            ("cell_model.sha256", |s| {
                s.cell_model.as_mut().unwrap().sha256.push('0')
            }),
            ("study.stored", |s| {
                s.study.stored = Some("study.json".into())
            }),
            ("study.stored", |s| {
                s.study.stored = Some("/inputs/study.json".into())
            }),
            ("study.stored", |s| s.study.stored = Some("inputs/".into())),
            ("scene.stored", |s| {
                s.scene.stored = Some("inputs/../zarr.json".into())
            }),
            ("vessels.name", |s| {
                s.vessels.as_mut().unwrap().name = "sets/set".into()
            }),
            ("study.name", |s| s.study.name = String::new()),
            ("scene.name", |s| s.scene.name = "..".into()),
            ("cell_model.name", |s| {
                s.cell_model.as_mut().unwrap().name = "a\0b.xml".into()
            }),
            ("study.stored", |s| {
                s.study.stored = Some("inputs/sub/study.json".into())
            }),
            ("study.stored", |s| {
                s.study.stored = Some("inputs/.x".into())
            }),
        ];
        for (needle, change) in cases {
            let mut m = recorded();
            change(&mut m.provenance.as_mut().unwrap().simulation);
            let e = m.check().unwrap_err().to_string();
            assert!(e.contains(needle), "{needle}: {e}");
        }
    }
}
