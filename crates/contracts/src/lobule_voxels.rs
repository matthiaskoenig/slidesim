//! A study of ideal lobules (a scene of `mesh.format` `lobules`) on the voxel engine: what the
//! engine takes of such a study ([`check_voxel_lobules`]), and the one function that maps a
//! lobule study of the finite elements to the voxel engine's study, listing every difference in
//! setup between the two runs ([`lobule_voxel_study`]). The finite elements run the study as it
//! is, or, beside the voxel engine, its isotropic variant ([`isotropic_study`]).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::study::{CellSolverKind, Coefficient, Condition, Perfusion, Study};
use crate::voxel::{check_isotropic, check_voxel_um};
use crate::{
    ContractError, DIFFUSION_RTOL_DOUBLE, DIFFUSION_RTOL_SINGLE, LobuleSpec, MeshSource,
    PERFUSION_RTOL, Precision, SINGLE_CELLS_RTOL_MIN, Scene, VoxelOptions, check_voxels,
};

fn invalid(message: String) -> ContractError {
    ContractError::Invalid(message)
}

/// Checks the parts of a study that a scene of ideal lobules, `spec`, decides for the voxel
/// engine; [`check_voxels`] runs it before the checks every voxel study gets (the fields, the
/// cells, the curve step).
///
/// - `voxel.voxel_um` is required: the edge of the grid the lobules are voxelized on.
/// - `perfusion` is required, with the pressures of the portal walls (`corner.tag`) and of the
///   central walls (`centre.tag`) and of no other tag, the portal pressure above the central
///   one: the blood enters a lobule at its portal veins and leaves at its central vein.
/// - The tissue is isotropic and uniform: a constant `k_across`, no `k_along` and no `direction`;
///   no `terminal_conductance_total_um3_per_s_pa` (no vessel trees).
/// - A field's boundaries and the tables of `voxel.inflow` are on `corner.tag` alone, where the
///   blood enters (a field's boundary a `dirichlet` concentration: [`crate::voxel_field`]
///   refuses a flux), and every field has one of them: the engine holds the field there at
///   the concentration given, at 0 without one, a sink where the finite elements have a wall
///   without diffusive flux.
/// - No `bile`: the voxel engine's bile drains through a biliary tree, which lobules lack.
/// - The cell parameters are numbers or tables over the lobules' zonation map
///   (`zonation.map`), as is a `replace` (its map and its value): the voxel engine takes each
///   at the zonation of the voxel's centre.
///
/// The regions and levels of the observation (`voxel.regions`, `voxel.images`, `voxel.mri`)
/// need the grid, which the engine builds from the lobules: it checks them then
/// ([`crate::check_observation_grid`]).
pub fn check_voxel_lobules(study: &Study, spec: &LobuleSpec) -> Result<(), ContractError> {
    let (corner, centre) = (&spec.corner.tag, &spec.centre.tag);
    if study.voxel.as_ref().is_none_or(|v| v.voxel_um.is_none()) {
        return Err(invalid(
            "voxel.voxel_um: a lobules scene runs on a voxel grid of the edge voxel.voxel_um in \
             um, which the study does not give"
                .into(),
        ));
    }
    let Some(perfusion) = &study.perfusion else {
        return Err(invalid(format!(
            "a lobules scene is perfused on the voxel engine: the study needs a perfusion section \
             with the pressures of ['{corner}', '{centre}']"
        )));
    };
    check_lobule_perfusion(perfusion, spec)?;
    if study.bile.is_some() {
        return Err(invalid(
            "bile: a lobules scene has no biliary tree, which the voxel engine's bile drains \
             through"
                .into(),
        ));
    }
    let inflow_only = |what: String, tag: &str| {
        if tag == corner {
            Ok(())
        } else {
            Err(invalid(format!(
                "{what} '{tag}': the voxel engine takes a concentration where the blood enters a \
                 lobule, at '{corner}'"
            )))
        }
    };
    for f in &study.fields {
        for b in &f.boundaries {
            inflow_only(format!("field '{}': boundary", f.id), &b.tag)?;
        }
        let held = (f.boundaries.iter())
            .any(|b| b.tag == *corner && matches!(b.condition, Condition::Dirichlet { .. }))
            || (study.voxel.iter().flat_map(|v| &v.inflow)).any(|i| i.field == f.id);
        if !held {
            return Err(invalid(format!(
                "field '{}': no dirichlet on '{corner}': the voxel engine holds a field at the \
                 portal walls at the concentration given there, which the blood carries in; \
                 without one it would hold it at 0, a sink where the finite elements have a \
                 wall without diffusive flux",
                f.id
            )));
        }
    }
    for (n, inflow) in study.voxel.iter().flat_map(|v| &v.inflow).enumerate() {
        inflow_only(format!("voxel.inflow[{n}]: tag"), &inflow.tag)?;
    }
    let zonation = &spec.zonation.map;
    for (i, p) in study.cells.iter().flat_map(|c| &c.parameters).enumerate() {
        let mut maps: Vec<&str> = p.value.maps().into_iter().collect();
        if let Some(r) = &p.replace {
            maps.push(&r.map);
            maps.extend(r.value.maps());
        }
        if let Some(map) = maps.into_iter().find(|m| m != zonation) {
            return Err(invalid(format!(
                "cells.parameters[{i}] '{}': map '{map}': the voxel engine takes a number or a \
                 table over the lobules' zonation map '{zonation}', at the centre of each voxel",
                p.id
            )));
        }
    }
    Ok(())
}

/// Checks the perfusion of a lobules scene `spec` on the voxel engine: the pressures of the
/// portal walls (`corner.tag`) and of the central walls (`centre.tag`) and of no other tag, the
/// portal pressure above the central one; an isotropic and uniform tissue (a constant
/// `k_across`, no `k_along` and no `direction`, the permeability and the viscosity finite and
/// positive); no `terminal_conductance_total_um3_per_s_pa` (no vessel trees).
/// [`check_voxel_lobules`] checks it with the rest of the study, and the voxel engine before it
/// assembles the lobules' perfusion.
pub fn check_lobule_perfusion(
    perfusion: &Perfusion,
    spec: &LobuleSpec,
) -> Result<(), ContractError> {
    check_lobule_pressures(perfusion, &spec.corner.tag, &spec.centre.tag)?;
    check_isotropic(perfusion)?;
    if !perfusion.terminal_conductance_total_um3_per_s_pa.is_empty() {
        return Err(invalid(
            "perfusion.terminal_conductance_total_um3_per_s_pa: a lobules scene has no vessel \
             trees, whose terminals it is for"
                .into(),
        ));
    }
    Ok(())
}

/// The pressures of a lobules scene's perfusion: those of `corner` and `centre`, of no other
/// tag, the corner's above the centre's.
fn check_lobule_pressures(
    perfusion: &Perfusion,
    corner: &str,
    centre: &str,
) -> Result<(), ContractError> {
    if let Some(b) = (perfusion.boundaries.iter()).find(|b| b.tag != corner && b.tag != centre) {
        return Err(invalid(format!(
            "perfusion.boundaries: '{}' is no wall of a lobules scene on the voxel engine, whose \
             pressures are those of the portal walls '{corner}' and the central walls '{centre}'",
            b.tag
        )));
    }
    let pressure = |tag: &str| {
        let boundary = perfusion.boundaries.iter().find(|b| b.tag == tag);
        boundary.map(|b| b.pressure).ok_or_else(|| {
            invalid(format!(
                "perfusion.boundaries: a lobules scene on the voxel engine needs the pressure of \
                 '{tag}'"
            ))
        })
    };
    let (portal, central) = (pressure(corner)?, pressure(centre)?);
    if portal <= central {
        return Err(invalid(format!(
            "perfusion.boundaries: the pressure of '{corner}' ({portal} Pa) must be above that of \
             '{centre}' ({central} Pa): the blood enters a lobule at its portal veins and leaves \
             at its central vein"
        )));
    }
    Ok(())
}

/// One difference in setup between a lobule study on the finite elements and its mapping to the
/// voxel engine ([`lobule_voxel_study`]), for the app and the command line to list beside the
/// results (a mapped run's summary keeps them, [`crate::VoxelMappingSummary`]): the key of the
/// study it concerns, what each engine runs and why they differ.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SetupDifference {
    /// The key of the study, such as `perfusion` or `cells.solver`.
    pub key: String,
    /// What the finite elements run.
    pub fem: String,
    /// What the voxel engine runs.
    pub voxel: String,
    /// Why the two differ.
    pub why: String,
}

/// A lobule study mapped to the voxel engine ([`lobule_voxel_study`]).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LobuleMapping {
    /// The study of the voxel engine: the lobule study with `voxel.voxel_um`, its tissue
    /// isotropic and without the options only the finite elements read.
    pub study: Study,
    /// Every difference in setup between the two runs, in the order: `perfusion`, `mesh`,
    /// `cells.solver`, `cells.outputs`, `solver` (with the GPU's precision), `result.raster`;
    /// each where it applies.
    pub differences: Vec<SetupDifference>,
}

/// The study with an isotropic tissue: its perfusion without `k_along` and `direction`, so the
/// permeability is `k_across` in every direction, as the voxel engine runs it. The finite elements
/// run it beside the voxel engine, so that the two compare like for like; a study without
/// perfusion is returned as it is.
pub fn isotropic_study(study: &Study) -> Study {
    let mut isotropic = study.clone();
    if let Some(perfusion) = &mut isotropic.perfusion {
        perfusion.k_along = None;
        perfusion.direction = None;
    }
    isotropic
}

/// Maps a lobule study of the finite elements, `study` of the lobules scene `scene`, to the
/// voxel engine at the voxel edge `voxel_um`: the one source of the voxel study of a lobule, so
/// that no second study file is kept in step.
///
/// It refuses, naming the key and the reason, what has no voxel counterpart: `time.adaptive`
/// (the voxel engine steps with `time.dt`), `cells.areas` (a voxel grid has no area tags), a
/// flux boundary, a `decay` or a `source`, a coefficient table on a field, a concentration on
/// the central walls, a study with a `voxel` section already, and whatever else [`check_voxels`]
/// refuses of the mapped study. It drops what only the finite elements read (`mesh`, `solver`,
/// `result`, `cells.outputs`), makes the tissue isotropic ([`isotropic_study`]), sets
/// `voxel.voxel_um` and `voxel.precision` (double where the cells' `rtol` is below
/// [`SINGLE_CELLS_RTOL_MIN`], else single). Every difference in setup it makes or leaves is
/// listed in [`LobuleMapping::differences`]: the anisotropy of the perfusion and its size, the
/// mesh against the voxel edge, the cell solvers, the model's outputs, the solvers' tolerances and
/// precision, and the raster where the study writes one.
pub fn lobule_voxel_study(
    study: &Study,
    scene: &Scene,
    voxel_um: f64,
) -> Result<LobuleMapping, ContractError> {
    let MeshSource::Lobules(spec) = &scene.mesh else {
        return Err(invalid(format!(
            "the mapping to the voxel engine takes a study of a lobules scene, and this scene is \
             {}",
            crate::voxel::format_name(&scene.mesh)
        )));
    };
    check_voxel_um(voxel_um)?;
    if study.voxel.is_some() {
        return Err(invalid(
            "voxel: the study is one of the voxel engine already (it has a voxel section), and \
             the mapping takes a study of the finite elements: run it as it is"
                .into(),
        ));
    }
    if study.time.adaptive {
        return Err(invalid(
            "time.adaptive: the voxel engine steps with the fixed time.dt, and has no adaptive \
             steps: set adaptive to false"
                .into(),
        ));
    }
    for f in &study.fields {
        if let Some(b) =
            (f.boundaries.iter()).find(|b| matches!(b.condition, Condition::Flux { .. }))
        {
            return Err(invalid(format!(
                "field '{}': boundary '{}': a flux has no voxel counterpart, the voxel engine \
                 takes a concentration (dirichlet) where the blood enters a lobule, at '{}'",
                f.id, b.tag, spec.corner.tag
            )));
        }
    }
    let mut mapped = isotropic_study(study);
    mapped.mesh = Default::default();
    mapped.solver = Default::default();
    mapped.result = None;
    if let Some(cells) = &mut mapped.cells {
        cells.outputs.clear();
        cells.solver = CellSolverKind::Batched;
    }
    let precision = precision_of(study);
    mapped.voxel = Some(VoxelOptions {
        voxel_um: Some(voxel_um),
        precision,
        // without cells a curve time a step, not the engine's default of one a second (each a
        // stop of the transport): the finite elements' courses have a point a step
        curve_dt: study.cells.is_none().then_some(study.time.dt),
        ..VoxelOptions::default()
    });
    check_voxels(&mapped, scene)?;
    let differences = differences(study, scene, spec, voxel_um, precision);
    Ok(LobuleMapping {
        study: mapped,
        differences,
    })
}

/// The precision of the mapped study on a GPU: double where the cells' `rtol` is below
/// [`SINGLE_CELLS_RTOL_MIN`], which the cells in single cannot hold (and a GPU in single would
/// refuse), else single.
fn precision_of(study: &Study) -> Precision {
    match &study.cells {
        Some(cells) if cells.rtol < SINGLE_CELLS_RTOL_MIN => Precision::Double,
        _ => Precision::Single,
    }
}

/// The differences in setup between the finite elements running `study` and the voxel engine
/// running its mapping at `voxel_um`, in the order of [`LobuleMapping::differences`].
fn differences(
    study: &Study,
    scene: &Scene,
    spec: &LobuleSpec,
    voxel_um: f64,
    precision: Precision,
) -> Vec<SetupDifference> {
    let difference = |key: &str, fem: String, voxel: String, why: &str| SetupDifference {
        key: key.into(),
        fem,
        voxel,
        why: why.into(),
    };
    let mut differences = Vec::new();
    if let Some(p) = &study.perfusion
        && let (Some(k_along), Some(direction), Coefficient::Constant(k_across)) =
            (&p.k_along, &p.direction, &p.k_across)
    {
        let (along, size) = match k_along {
            Coefficient::Constant(k) => (format!("{k} um^2"), (k - k_across).abs() / k_across),
            Coefficient::Table(t) => (
                format!("a table over the map '{}'", t.map),
                (t.points.iter())
                    .map(|[_, k]| (k - k_across).abs() / k_across)
                    .fold(0.0, f64::max),
            ),
        };
        differences.push(difference(
            "perfusion",
            format!(
                "anisotropic: k_along {along} along the gradient of the map '{}', k_across \
                 {k_across} um^2 across it",
                direction.map
            ),
            format!("isotropic: k_across {k_across} um^2 in every direction"),
            &format!(
                "the voxel engine's permeability is isotropic: a tensor on a voxel grid needs a \
                 wider stencil, whose face flows no longer follow one pressure order, which its \
                 upwind sweep relies on; k_along differs from k_across by {:.0} %, and run beside \
                 the voxel engine the finite elements take the isotropic variant",
                100.0 * size
            ),
        ));
    }
    let elements = if scene.dimension == 2 {
        "triangles"
    } else {
        "tetrahedra"
    };
    let refinements = match study.mesh.refinements {
        0 => "no uniform refinement".to_string(),
        1 => "1 uniform refinement".to_string(),
        n => format!("{n} uniform refinements"),
    };
    let thickness = if scene.dimension == 2 {
        ", one voxel thick"
    } else {
        ""
    };
    let per_layer = if scene.dimension == 2 {
        format!(
            "; its amounts and flows are those of a layer {voxel_um} um thick (mM um^3, \
             um^3/s): over {voxel_um} they are the finite elements' per um (mM um^2, um^2/s)"
        )
    } else {
        String::new()
    };
    differences.push(difference(
        "mesh",
        format!(
            "{elements} of {} um at the vein walls to {} um in the interior, {refinements}",
            spec.size.wall_um, spec.size.interior_um
        ),
        format!(
            "a grid of voxels of {voxel_um} um{thickness}, each holding its tissue \
             fraction{per_layer}"
        ),
        "the finite elements grade their mesh to the vein walls; the voxel grid is uniform and \
         cuts the walls, which each voxel's tissue fraction and the distance of its faces to a \
         wall carry",
    ));
    if let Some(cells) = &study.cells {
        let fem = match cells.solver {
            CellSolverKind::Batched => {
                "batched: the cells of a process as one kernel, RODAS4 per cell"
            }
            CellSolverKind::Engine => "engine: sbmlsim-core's engine per cell, CVODE or IDA",
        };
        differences.push(difference(
            "cells.solver",
            fem.into(),
            "Rodas3 per tissue voxel".into(),
            "the voxel engine integrates the cell models by its own Rosenbrock method on the CPU \
             and on a GPU; both hold the cells to cells.rtol and cells.atol",
        ));
    }
    if let Some(cells) = study.cells.as_ref().filter(|c| !c.outputs.is_empty()) {
        differences.push(difference(
            "cells.outputs",
            format!("the model's outputs {:?} per cell", cells.outputs),
            "none: the cells' species states and totals, not the model's other outputs".into(),
            "the voxel engine writes the states of the cells' species per voxel and their totals; \
             the mapped study leaves cells.outputs out",
        ));
    }
    let petsc = if study.solver.petsc_options.is_empty() {
        String::new()
    } else {
        format!(", PETSc options '{}'", study.solver.petsc_options)
    };
    let (precision, why_precision) = match precision {
        Precision::Double => ("double", "the cells' rtol is below what single holds"),
        Precision::Single => ("single", "the cells' rtol allows it, and single is faster"),
    };
    differences.push(difference(
        "solver",
        format!(
            "linear_rtol {:e}{petsc}, in double",
            study.solver.linear_rtol
        ),
        format!(
            "its own tolerances: the perfusion solved to a relative residual of \
             {PERFUSION_RTOL:e}, each step's diffusion to {DIFFUSION_RTOL_DOUBLE:e} in double and \
             {DIFFUSION_RTOL_SINGLE:e} in single; on a GPU in voxel.precision {precision} (the \
             CPU computes in double)"
        ),
        &format!(
            "solver sets the tolerance of the finite elements' solves; the voxel engine solves to \
             tolerances of its own, on a GPU in {precision}: {why_precision}"
        ),
    ));
    if let Some(raster) = study.result.as_ref().and_then(|r| r.raster.as_ref()) {
        differences.push(difference(
            "result.raster",
            format!(
                "a raster pyramid of {} um per pixel, {} levels",
                raster.um_per_px, raster.levels
            ),
            "none: the voxel store holds the grid and its coarser levels".into(),
            "the raster samples the finite elements' mesh on a pixel grid; the voxel engine's \
             grid is one already",
        ));
    }
    differences
}
