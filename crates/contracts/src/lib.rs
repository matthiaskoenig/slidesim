//! Versioned JSON input contracts of voxstrata: `scene/1`, `polygons/1` and `study/1`, and the
//! output contracts `result/4` and `summary.json` of the finite elements and `result/5` and
//! `voxel-summary/2` of the voxel engine. A scene of `format: "voxels"` and a study with `voxel`
//! options are run by the voxel engine ([`runs_on_voxels`]), every other study by the finite
//! elements; a lobule study of the finite elements maps to the voxel engine by
//! [`lobule_voxel_study`].
//!
//! Units are fixed: length um, time s, concentration mM; diffusion um^2/s,
//! decay 1/s, source mM/s, flux mM*um/s, pressure Pa, permeability um^2, viscosity Pa*s,
//! velocity um/s, porosity dimensionless, `g0` 1/um.

/// What the refusal of a store written before the rename to voxstrata says to do, after what was
/// found (the old version of a store or its root attribute).
pub const PRE_VOXSTRATA_REFUSED: &str = "written by slidesim: rerun it with voxstrata"; // voxstrata-rename: keep

mod error;
mod lobule_voxels;
mod polygons;
mod reserved;
mod result;
mod result_voxel;
mod run;
mod scene;
mod study;
mod summary;
mod voxel;
mod voxel_summary;

pub use error::ContractError;
pub use lobule_voxels::{
    LobuleMapping, SetupDifference, check_lobule_perfusion, check_voxel_lobules, isotropic_study,
    lobule_voxel_study,
};
pub use polygons::{AreaPolygon, EdgeChain, POLYGONS_VERSION, Polygons, schema_polygons};
pub use reserved::{RESERVED_TAGS, check_tag_name};
pub use result::{RESULT_VERSION, RasterMeta, ResultField, ResultMeta, ResultTag, schema_result};
pub use result_voxel::{
    CompositionRecord, Derivation, DerivationInput, DeviceRecord, EngineRecord, FieldRuntime,
    GridMeta, INPUTS_DIR, ImageInfo, ImageKind, InfrastructureRecord, InputFile, Parameter,
    Provenance, RESULT_VOXEL_CONTRACT, RunRecord, RuntimesRecord, SimulationRecord, Source,
    VESSEL_ARRAYS, VoxelResultMeta, VoxelsRecord, is_file_name, is_input_name, schema_image_info,
    schema_result_voxel,
};
pub use run::{BuildInfo, RunInfo, schema_run, utc_text, without_directories};
pub use scene::{
    AxialSpec, HoleSpec, LengthUnit, LobuleSize, LobuleSpec, MAX_LOBULE_RINGS, MapSpec, MeshSource,
    SCENE_VERSION, Scene, SizeField, Slide, TerminalKind, Units, VesselSize, VesselSpec,
    ZonationSpec, schema_scene,
};
pub use study::{
    BILE_K_UM2, Bile, BoundarySpec, CellParameter, CellSolverKind, CellsSpec, Coefficient,
    Condition, DEFAULT_LINEAR_RTOL, Direction, FieldSpec, MeshOptions, Perfusion, Phase,
    PressureBoundary, RasterOptions, Replace, ResultOptions, STUDY_VERSION, SolverOptions,
    SpeciesLink, Study, Table, TerminalTree, TimeSpec, VolumeLink, check_cells, check_maps,
    schema_study,
};
pub use summary::{
    Attempts, BalanceSummary, BuildsSummary, CellsSummary, FieldSummary, ImbalanceSummary,
    InflowSummary, IslandsSummary, PartitionSummary, Passes, PerfusionSummary, Seconds,
    SolverSummary, Summary, ThreadsSource, ThreadsSummary, schema_summary,
};
pub use voxel::{
    CHUNK, CURVE_TIMES_LIMIT, CtAgent, CtProtocol, DEFAULT_CURVE_DT, DIFFUSION_RTOL_DOUBLE,
    DIFFUSION_RTOL_SINGLE, GADOXETATE_R1_CELLS, ImageOutput, Inflow, MriAgent, MriProtocol,
    PERFUSION_RTOL, Precision, REGIONS_LIMIT, SINGLE_CELLS_RTOL_MIN, Shares, VoxelField,
    VoxelOptions, VoxelRegion, VoxelSpec, VoxelTerminals, ZIEMIAN_2021_BILE_R1,
    ZIEMIAN_2021_BLOOD_R1, check_bile, check_cells_precision, check_fem, check_observation_grid,
    check_voxel_bile, check_voxel_cells, check_voxel_perfusion, check_voxels, grid_dims,
    level_dims, runs_on_voxels, voxel_field,
};
pub use voxel_summary::{
    BileTerminalFlow, DeviceChoice, DeviceSummary, TagFlow, TerminalFlow, VOXEL_SUMMARY_VERSION,
    VoxelBileSummary, VoxelCellLink, VoxelCellsSummary, VoxelCellsTimings, VoxelDevice,
    VoxelDiffusionSummary, VoxelFluidBalance, VoxelLumenCounts, VoxelLumenPhases,
    VoxelMappingSummary, VoxelObservationSummary, VoxelObservationTimings, VoxelPerfusionSummary,
    VoxelPhases, VoxelPreconditioner, VoxelSummary, VoxelSweepOrder, VoxelTransportSummary,
    VoxelTransportTimings, VoxelWellLinks, schema_voxel_summary,
};

use std::path::{Path, PathBuf};

/// Directory against which relative paths of the contract at `origin` resolve.
fn base_dir(origin: &Path) -> PathBuf {
    let parent = origin.parent().unwrap_or(Path::new(""));
    std::path::absolute(parent).unwrap_or_else(|_| parent.to_path_buf())
}

/// Resolve `p` against `base` (absolute paths are kept).
fn resolve(base: &Path, p: &Path) -> PathBuf {
    base.join(p)
}

fn read_json(path: &Path) -> Result<serde_json::Value, ContractError> {
    read_json_bytes(path).map(|(value, _)| value)
}

/// The JSON of the file `path` with the bytes it was read from.
fn read_json_bytes(path: &Path) -> Result<(serde_json::Value, Vec<u8>), ContractError> {
    let bytes = std::fs::read(path).map_err(|e| ContractError::Io {
        path: path.to_path_buf(),
        source: e,
    })?;
    let value = serde_json::from_slice(&bytes).map_err(|e| ContractError::Parse {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    Ok((value, bytes))
}

fn check_version(value: &serde_json::Value, expected: &'static str) -> Result<(), ContractError> {
    match value.get("version").and_then(|v| v.as_str()) {
        Some(v) if v == expected => Ok(()),
        Some(v) => Err(ContractError::UnsupportedVersion {
            found: v.to_string(),
            expected,
        }),
        None => Err(ContractError::Invalid(format!(
            "missing string field 'version', expected '{expected}'"
        ))),
    }
}
