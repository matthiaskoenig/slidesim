//! The record of a run (`contracts::Provenance`), which its store holds: the input files and
//! their digests ([`run_inputs`]), the engine, read when it was compiled (`build.rs`), the grid
//! and what it is made of ([`composition`]), the command line without directories, and the host
//! and its CUDA devices, read where the run runs; and the description of each image of the store
//! ([`images`]).

#[cfg(test)]
mod git;
mod host;
pub mod images;

use std::collections::BTreeMap;
use std::io::{self, Read};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use contracts::{
    CompositionRecord, ContractError, DeviceRecord, EngineRecord, INPUTS_DIR, InfrastructureRecord,
    InputFile, Scene, SimulationRecord, Study, VoxelsRecord,
};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use vessels::TreeId;

use crate::bile::Secreting;
use crate::reduce::{Accumulator, Neumaier, grid_sum};
use crate::{CudaDevice, Grid, PerfusionProblem, VesselGraph, VoxelError};

/// The name of the resolved study in the store's [`INPUTS_DIR`], the record's `settings`: the
/// study as the run loaded it, written back by its contract (which leaves out what it writes no
/// default of), its paths cut to their file names ([`Study::without_directories`]) and its scene
/// and cell model named by their copies. What the run resolved beyond it is in the record's
/// `run` and in the images' descriptions.
pub const RESOLVED_STUDY: &str = "study.resolved.json";

/// The engine as it was built: its version, the git commit and dirty state of its source
/// (`None` outside a git checkout), its build profile and its Rust compiler. The engine is always
/// built with CUDA: it loads the driver and NVRTC at run time, where they are.
pub fn engine_record() -> EngineRecord {
    let commit = Some(env!("VOXEL_COMMIT")).filter(|c| !c.is_empty());
    let dirty = match env!("VOXEL_DIRTY") {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    };
    EngineRecord {
        version: env!("CARGO_PKG_VERSION").to_string(),
        commit: commit.map(str::to_string),
        dirty,
        profile: env!("VOXEL_PROFILE").to_string(),
        rustc: env!("VOXEL_RUSTC").to_string(),
        cuda: true,
    }
}

/// The machine a run runs on: the host's name, operating system, kernel, CPU, cores and memory,
/// and the CUDA devices `devices` of the run (none for a run on the CPU). What cannot be read is
/// `"unknown"`, or 0, never an error: a record that misses a fact of the machine still records
/// the run.
pub fn infrastructure(devices: &[&CudaDevice]) -> InfrastructureRecord {
    let host = host::Host::read();
    InfrastructureRecord {
        host: host.name,
        os: host.os,
        kernel: host.kernel,
        cpu: host.cpu,
        cores: host.cores,
        memory_bytes: host.memory_bytes,
        devices: devices.iter().map(|device| device_record(device)).collect(),
    }
}

/// The record of `device`: its ordinal, name, compute capability and memory, the versions of the
/// CUDA driver, runtime and NVRTC ([`CudaDevice::versions`]), and the physical card's PCI bus id
/// and UUID (the ordinal is that among the devices `CUDA_VISIBLE_DEVICES` shows).
fn device_record(device: &CudaDevice) -> DeviceRecord {
    let (major, minor) = device.compute_capability();
    let (driver, cuda_runtime, nvrtc) = device.versions();
    DeviceRecord {
        index: device.ordinal(),
        name: device.name().to_string(),
        compute_capability: [major, minor],
        memory_bytes: device.total_memory(),
        driver,
        cuda_runtime,
        nvrtc,
        pci_bus_id: device.pci_bus_id().ok(),
        uuid: device.uuid().ok(),
    }
}

/// The input files of a run as its record and its store take them.
#[derive(Debug, Clone, PartialEq)]
pub struct RunInputs {
    /// The records of the study, the scene, the vessel set (where the scene has one) and the
    /// cell model.
    pub simulation: SimulationRecord,
    /// The study as the run loaded it ([`RESOLVED_STUDY`]), a JSON object.
    pub settings: serde_json::Value,
    /// The files the store copies into its [`INPUTS_DIR`], by name: the study and the scene with
    /// their paths cut to their file names, the resolved study and, with cells, the cell model
    /// as written.
    pub files: Vec<(String, Vec<u8>)>,
}

/// The input files of the run of the study `study`, loaded from the file `study_path` of the bytes
/// `study_bytes`, its scene (`study.scene`) loaded from `scene_bytes`, with cells its cell model
/// (`cells.model`, relative to the study's directory) read as `model_bytes`
/// ([`crate::cells::CellModel::sbml`]), and of its vessel set in the directory `vessels`
/// ([`vessel_set`]; `None` for a lobules scene, which has none). The record has the name (the
/// file's own, whatever it is), the SHA-256 and the size of the bytes of each file as the run read
/// them; the store holds each copy by a plain name of its own ([`stored_name`]): the study and the
/// scene with each of their paths cut to its file name (`Study::json_without_directories`,
/// `Scene::json_without_directories`) and the study's scene and cell model named by their copies'
/// names, so that the copies name no directory of the machine and the stored study loads with the
/// stored scene and model beside it, the cell model as written, and the resolved study
/// ([`RESOLVED_STUDY`]), its scene and model named so too; the vessel set, of any size, digested
/// but not stored.
///
/// Errors: [`VoxelError::Store`] for a vessel set that cannot be read, a path that names no file
/// and a study with cells without `model_bytes`; [`VoxelError::Contract`] for a study or a scene
/// whose bytes are no JSON.
pub fn run_inputs(
    study_path: &Path,
    study: &Study,
    study_bytes: &[u8],
    scene_bytes: &[u8],
    model_bytes: Option<&[u8]>,
    vessels: Option<&Path>,
) -> Result<RunInputs, VoxelError> {
    let unread = |path: &Path, e: io::Error| {
        VoxelError::Store(format!(
            "cannot read the input file {}: {e}",
            path.display()
        ))
    };
    let named = |path: &Path| file_name(path).map_err(|e| unread(path, e));
    // The copies' names, each its own: the resolved study's and a Zarr node's metadata taken.
    let mut taken = vec![RESOLVED_STUDY.to_string(), "zarr.json".to_string()];
    let mut copy_name = |name: &str| {
        let plain = stored_name(name, &taken);
        taken.push(plain.clone());
        plain
    };
    let study_name = named(study_path)?;
    let study_copy_name = copy_name(&study_name);
    let scene_name = named(&study.scene)?;
    let scene_copy_name = copy_name(&scene_name);
    let model_path = (study.cells.as_ref()).map(|cells| {
        study_path
            .parent()
            .unwrap_or(Path::new(""))
            .join(&cells.model)
    });
    let model_names = match &model_path {
        Some(path) => {
            let name = named(path)?;
            let copy = copy_name(&name);
            Some((name, copy))
        }
        None => None,
    };
    // A copy of a JSON file of the run with its paths cut to their file names.
    let without_directories = |path: &Path, bytes: &[u8], cut: fn(&mut serde_json::Value)| {
        let mut value: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| ContractError::Parse {
                path: path.to_path_buf(),
                message: e.to_string(),
            })?;
        cut(&mut value);
        let text = serde_json::to_string_pretty(&value).expect("JSON is JSON") + "\n";
        Ok::<_, VoxelError>(text.into_bytes())
    };
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    let mut stored = |name: &str, copy_name: &str, read: &[u8], copy: Vec<u8>| {
        let record = input_of(name, read, Some(&format!("{INPUTS_DIR}/{copy_name}")));
        files.push((copy_name.to_string(), copy));
        record
    };
    // The study's copy names its scene and cell model by their copies' names.
    let copy_names = |value: &mut serde_json::Value| {
        value["scene"] = scene_copy_name.clone().into();
        if let (Some(cells), Some((_, model))) = (value.get_mut("cells"), &model_names) {
            cells["model"] = model.clone().into();
        }
    };
    let mut study_copy: serde_json::Value = serde_json::from_slice(&without_directories(
        study_path,
        study_bytes,
        Study::json_without_directories,
    )?)
    .expect("the copy is JSON");
    copy_names(&mut study_copy);
    let study_copy = serde_json::to_string_pretty(&study_copy).expect("JSON is JSON") + "\n";
    let study_record = stored(
        &study_name,
        &study_copy_name,
        study_bytes,
        study_copy.into_bytes(),
    );
    let scene_copy =
        without_directories(&study.scene, scene_bytes, Scene::json_without_directories)?;
    let scene = stored(&scene_name, &scene_copy_name, scene_bytes, scene_copy);
    let cell_model = match (&model_path, &model_names) {
        (Some(path), Some((name, copy_name))) => {
            let Some(bytes) = model_bytes else {
                return Err(VoxelError::Store(format!(
                    "the bytes of the cell model {} are not given",
                    path.display()
                )));
            };
            Some(stored(name, copy_name, bytes, bytes.to_vec()))
        }
        _ => None,
    };
    let vessels = (vessels.map(|dir| vessel_set(dir).map_err(|e| unread(dir, e)))).transpose()?;
    let mut settings = serde_json::to_value(study.without_directories()).expect("a study is JSON");
    copy_names(&mut settings);
    let resolved = serde_json::to_string_pretty(&settings).expect("a study is JSON") + "\n";
    files.push((RESOLVED_STUDY.to_string(), resolved.into_bytes()));
    Ok(RunInputs {
        simulation: SimulationRecord {
            study: study_record,
            scene,
            vessels,
            cell_model,
        },
        settings,
        files,
    })
}

/// The record of the file `path`: its name, the SHA-256 and the size of its bytes, and `stored`,
/// the path of its copy in the store (`None` where it is not stored).
///
/// Errors: those of reading the file, and [`io::ErrorKind::InvalidInput`] for a path without a
/// file name.
pub fn input_file(path: &Path, stored: Option<&str>) -> io::Result<InputFile> {
    let bytes = std::fs::read(path)?;
    Ok(input_of(&file_name(path)?, &bytes, stored))
}

/// The record of the input file `name` of the bytes `bytes`, its copy in the store at `stored`.
fn input_of(name: &str, bytes: &[u8], stored: Option<&str>) -> InputFile {
    InputFile {
        name: name.to_string(),
        sha256: hex(&Sha256::digest(bytes)),
        bytes: bytes.len() as u64,
        stored: stored.map(str::to_string),
    }
}

/// The record of the vessel set in the directory `dir`, a directory not stored: its name, the
/// total size of the files the run reads of it (`graphs/<tree>.arrow` of the trees A, P, V and,
/// where the set has it, B, and `graphs/T.arrow`), and the SHA-256 of their listing as
/// `sha256sum` prints it in the directory, in the order of their names (`sha256sum
/// graphs/*.arrow | sha256sum` there, for a set of these files alone).
///
/// Errors: those of reading the files, and [`io::ErrorKind::InvalidInput`] for a directory
/// without a name.
pub fn vessel_set(dir: &Path) -> io::Result<InputFile> {
    let mut names: Vec<String> = (TreeId::ALL.iter().map(|id| id.letter()))
        .chain(["T"])
        .map(|tree| format!("graphs/{tree}.arrow"))
        .filter(|name| !(name == "graphs/B.arrow" && !dir.join(name).exists()))
        .collect();
    names.sort();
    let mut listing = String::new();
    let mut bytes = 0;
    for name in &names {
        let mut file = std::fs::File::open(dir.join(name))?;
        let mut hasher = Sha256::new();
        let mut buffer = vec![0; 1 << 20];
        loop {
            let n = file.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            hasher.update(&buffer[..n]);
            bytes += n as u64;
        }
        listing += &format!("{}  {name}\n", hex(&hasher.finalize()));
    }
    let named = dir.canonicalize()?;
    Ok(InputFile {
        name: file_name(&named)?,
        sha256: hex(&Sha256::digest(listing.as_bytes())),
        bytes,
        stored: None,
    })
}

/// The command line `args` as a record holds it, which names no directory of the machine: each
/// argument with a `/` cut to what follows its last `/` (`/usr/bin/voxstrata` is `voxstrata`,
/// `--out=/home/u/out/` is `out`), as the PETSc options of `result/4`
/// ([`contracts::without_directories`]).
pub fn command_line(args: &[String]) -> Vec<String> {
    (args.iter())
        .map(|arg| {
            let last = arg.split('/').rfind(|part| !part.is_empty());
            last.unwrap_or(arg).to_string()
        })
        .collect()
}

/// The time now, UTC, `YYYY-MM-DDTHH:MM:SSZ` ([`contracts::utc_text`]).
pub fn now_utc() -> String {
    let seconds = SystemTime::now().duration_since(UNIX_EPOCH);
    contracts::utc_text(seconds.map_or(0, |d| d.as_secs()))
}

/// The most memory the process has held in the host's RAM so far, in bytes (`VmHWM` of
/// `/proc/self/status`); `None` where it cannot be read.
pub fn host_peak_bytes() -> Option<u64> {
    host::peak_resident_bytes()
}

/// The record of the voxel grid `grid`: its corner, voxel size and dims, the dims of each level
/// of its pyramids ([`contracts::level_dims`]) and its voxels.
pub fn voxels(grid: &Grid) -> VoxelsRecord {
    VoxelsRecord {
        min_um: grid.min_um,
        voxel_um: grid.voxel_um,
        dims: grid.dims,
        levels: contracts::level_dims(grid.dims),
        voxels: grid.len() as u64,
    }
}

/// What the grid of the blood's problem `problem` is made of, with the bile's problem `bile` and
/// the voxels that secrete `secreting` of a run with the bile phase: the voxels with tissue (a
/// tissue fraction above 0, not held) and the tissue's volume, the sum of the tissue
/// fraction times the voxel's volume over them (in a fixed order, the same on any number of
/// threads: [`grid_sum`]); the blood's volume, the tissue's times `blood_porosity` (the porosity
/// of the study's first field of the blood phase), and the bile's, the tissue's times the bile's
/// fraction; per tree of the graphs the run simulates (the blood's, and B's with the bile; none
/// with beads) the lumen volume of its pieces whose midpoint lies in the grid, its pieces,
/// terminals and roots; the held voxels (`held_voxels`), and those that secrete.
///
/// Runs on the threads of the rayon pool it is called in.
pub fn composition(
    problem: &PerfusionProblem,
    bile: Option<&PerfusionProblem>,
    secreting: Option<&Secreting>,
    blood_porosity: f64,
) -> CompositionRecord {
    let grid = &problem.grid;
    let fractions = &problem.fractions;
    let held = &problem.held_tag;
    let is_held = |v: usize| held.get(v).is_some_and(|&tag| tag != 0);
    let tissue = |v: usize| {
        (!is_held(v))
            .then(|| fractions.tissue(v))
            .filter(|&t| t > 0.0)
    };
    let volume = grid.voxel_um.powi(3);
    let tissue_um3 = grid_sum::<Neumaier>(grid.dims, |v| {
        tissue(v as usize).map(|t| f64::from(t) * volume)
    })
    .value();
    let tissue_voxels = (0..grid.len())
        .into_par_iter()
        .filter(|&v| tissue(v).is_some())
        .count() as u64;
    let mut record = CompositionRecord {
        tissue_voxels,
        tissue_um3,
        blood_um3: blood_porosity * tissue_um3,
        bile_um3: (bile.and_then(|b| b.bile.as_ref())).map(|b| b.fraction * tissue_um3),
        lumen_um3: BTreeMap::new(),
        pieces: BTreeMap::new(),
        terminals: BTreeMap::new(),
        roots: BTreeMap::new(),
        held_voxels: held.par_iter().filter(|&&tag| tag != 0).count() as u64,
        secreting_voxels: secreting.map(|s| {
            s.voxels
                .iter()
                .map(|word| u64::from(word.count_ones()))
                .sum()
        }),
    };
    for graph in std::iter::once(&problem.graph).chain(bile.map(|b| &b.graph)) {
        count_trees(graph, &mut record);
    }
    record
}

/// Adds the lumen volume, the pieces, the terminals and the roots of each tree of `graph` to
/// `record`.
fn count_trees(graph: &VesselGraph, record: &mut CompositionRecord) {
    let key = |tree: TreeId| tree.letter().to_string();
    for node in &graph.nodes {
        *record.pieces.entry(key(node.tree)).or_default() += 1;
        let lumen = record.lumen_um3.entry(key(node.tree)).or_default();
        if node.voxel.is_some() {
            *lumen += node.volume_um3;
        }
    }
    for terminal in &graph.terminals {
        *record.terminals.entry(key(terminal.tree)).or_default() += 1;
    }
    for root in &graph.roots {
        *record.roots.entry(key(root.tree)).or_default() += 1;
    }
}

/// The last component of `path`, which must have one.
fn file_name(path: &Path) -> io::Result<String> {
    (path.file_name())
        .map(|name| name.to_string_lossy().into_owned())
        .ok_or_else(|| {
            let message = format!("{} names no file", path.display());
            io::Error::new(io::ErrorKind::InvalidInput, message)
        })
}

/// The name of the copy in a store's [`INPUTS_DIR`] of an input file named `name`, a name of an
/// input file ([`contracts::is_input_name`]) none of `taken` is: `name` with each character but
/// ASCII letters, digits, `.`, `_` and `-` and a leading `.` replaced by `_`, and where that is
/// taken, `-2`, `-3`, ... before its first `.` (`my plain.study.json` is `my_plain.study.json`,
/// then `my_plain-2.study.json`).
pub fn stored_name(name: &str, taken: &[String]) -> String {
    let plain = |c: char| c.is_ascii_alphanumeric() || ['.', '_', '-'].contains(&c);
    let mut copy: String = (name.chars())
        .enumerate()
        .map(|(i, c)| {
            if plain(c) && !(i == 0 && c == '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if copy.is_empty() {
        copy.push('_');
    }
    if !taken.contains(&copy) {
        return copy;
    }
    let (stem, extension) = copy.split_at(copy.find('.').unwrap_or(copy.len()));
    (2..)
        .map(|n| format!("{stem}-{n}{extension}"))
        .find(|candidate| !taken.contains(candidate))
        .expect("a free name")
}

/// The bytes `bytes` in lowercase hex digits.
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
