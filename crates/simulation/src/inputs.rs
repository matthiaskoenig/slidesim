//! The inputs of a simulation ([`Inputs`]): the study, its scene, the cell model and, optionally,
//! a mesh in place of the meshing of the scene.

#[cfg(feature = "native")]
use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
#[cfg(not(feature = "native"))]
use cells::KernelLayout;
use contracts::{Scene, Study, check_cells, check_maps};
use mesher::GeneratedMesh;

use crate::OnEveryProcess;
use crate::coupled::linked_fields;

/// What a [`crate::Simulation`] is made of.
#[derive(Debug, Clone)]
pub struct Inputs {
    /// The `study/1`.
    pub study: Study,
    /// The `scene/1` of the study.
    pub scene: Scene,
    /// The SBML of the cell model of `study.cells` (none without `cells`), which the run
    /// compiles to native code. With the feature `native`.
    #[cfg(feature = "native")]
    pub model_sbml: Option<String>,
    /// The batched kernel of the cell model of `study.cells` (none without `cells`): the layout
    /// of `kernel.json`, whose `kernel.wasm` the host compiled from the SBML of the study and
    /// links (see `cells::KernelCells`). Without the feature `native` (the browser build).
    #[cfg(not(feature = "native"))]
    pub kernel: Option<KernelLayout>,
    /// The coarse mesh, in place of the mesh of the scene (as `slidesim mesh` writes it as
    /// `mesh.json`), of the dimension of the scene: the tags of the scene's mesh, refined
    /// `mesh.refinements` times. The scene gives the rest: its maps, and the zonation map of a
    /// `lobules` source, which is computed from the lobules at the vertices of this mesh. Only
    /// process 0's mesh is used.
    pub mesh: Option<GeneratedMesh>,
}

impl Inputs {
    /// The study of the file `study_path`, its scene and its cell model (the path of
    /// `cells.model` relative to the directory of the study), without a mesh: the scene is
    /// meshed. The study is checked against the scene before the model is read, as
    /// [`crate::Simulation::new`] checks it, so that an error of the study is reported first.
    /// With the feature `native`.
    ///
    /// Errors: those of [`Study::load`] and [`Scene::load`] and a cell model which cannot be read
    /// (not [`OnEveryProcess`]: a read of a file can fail on some processes only), and those of
    /// [`check_maps`] and [`check_cells`] and the fields linked to the cells, with the context
    /// [`OnEveryProcess`] (every process checks the same study and scene).
    #[cfg(feature = "native")]
    pub fn load(study_path: &Path) -> Result<Inputs> {
        let study = Study::load(study_path).context("cannot load the study")?;
        let scene = Scene::load(&study.scene).context("cannot load the scene")?;
        check(&study, &scene)?;
        let model_sbml = study
            .cells
            .as_ref()
            .map(|spec| {
                let path = study_path
                    .parent()
                    .unwrap_or(Path::new("."))
                    .join(&spec.model);
                std::fs::read_to_string(&path)
                    .with_context(|| format!("cannot read the cell model {}", path.display()))
            })
            .transpose()?;
        Ok(Inputs {
            study,
            scene,
            model_sbml,
            mesh: None,
        })
    }

    /// Whether the inputs have the cell model of `study.cells`.
    fn has_cell_model(&self) -> bool {
        #[cfg(feature = "native")]
        return self.model_sbml.is_some();
        #[cfg(not(feature = "native"))]
        return self.kernel.is_some();
    }
}

/// The error of a study with cells whose inputs have no cell model.
#[cfg(feature = "native")]
const NO_CELL_MODEL: &str = "cells: the inputs have no cell model";
#[cfg(not(feature = "native"))]
const NO_CELL_MODEL: &str = "cells: the inputs have no kernel of the cell model";

/// Checks the inputs before anything is made, as [`crate::Simulation::new`] does: in the browser
/// build a 2D scene, a mesh of the inputs of the dimension of the scene, a study of at least one
/// field, its times (again: a study may be changed after it was loaded), [`check`], no
/// `result.raster` with a 3D scene (raster output is 2D only), and with cells, in the browser build
/// a path other than the engine ([`cells::CellsError::EngineNeedsNative`], before the missing
/// kernel such a study may have) and a cell model (errors on every process, with
/// [`OnEveryProcess`]: every process has the inputs).
pub(crate) fn check_inputs(inputs: &Inputs) -> Result<()> {
    // The result of the browser build (result/1) holds triangles: a 3D scene is refused before
    // it is meshed and its flow solved.
    #[cfg(not(feature = "native"))]
    if inputs.scene.dimension == 3 {
        return Err(anyhow!(
            "a 3D scene: the browser build runs 2D scenes only (its result, result/1, holds \
             triangles); run 3D studies with the native slidesim"
        )
        .context(OnEveryProcess("invalid inputs")));
    }
    if let Some(mesh) = &inputs.mesh {
        let (m, s) = (mesh.dimension(), inputs.scene.dimension);
        if m != usize::from(s) {
            return Err(anyhow!("the mesh of the inputs is {m}D, the scene {s}D")
                .context(OnEveryProcess("invalid inputs")));
        }
    }
    ensure!(
        !inputs.study.fields.is_empty(),
        OnEveryProcess("the study has no fields")
    );
    inputs
        .study
        .time
        .validate()
        .context(OnEveryProcess("invalid study"))?;
    check(&inputs.study, &inputs.scene)?;
    if inputs.scene.dimension == 3
        && inputs
            .study
            .result
            .as_ref()
            .is_some_and(|r| r.raster.is_some())
    {
        return Err(
            anyhow!("result.raster: raster output is 2D only, the scene is 3D")
                .context(OnEveryProcess("invalid study")),
        );
    }
    #[cfg(not(feature = "native"))]
    if let Some(spec) = &inputs.study.cells
        && matches!(spec.solver, contracts::CellSolverKind::Engine)
    {
        return Err(anyhow::Error::new(cells::CellsError::EngineNeedsNative)
            .context(OnEveryProcess("invalid study")));
    }
    ensure!(
        inputs.study.cells.is_none() || inputs.has_cell_model(),
        OnEveryProcess(NO_CELL_MODEL)
    );
    Ok(())
}

/// Checks the study against its scene before anything is solved: the maps the study names are
/// in the scene ([`check_maps`]), its `cells` section against the study and the scene
/// ([`check_cells`]) and the fields linked to the cells ([`linked_fields`]). Every process has
/// the same inputs, so an error carries the context [`OnEveryProcess`] (`invalid study`).
pub(crate) fn check(study: &Study, scene: &Scene) -> Result<()> {
    let checked = || -> Result<()> {
        check_maps(study, scene)?;
        check_cells(study, scene)?;
        if let Some(spec) = &study.cells {
            linked_fields(study, spec)?;
        }
        Ok(())
    };
    checked().context(OnEveryProcess("invalid study"))
}
