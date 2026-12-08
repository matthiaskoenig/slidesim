//! Helpers of the cell tests: the gadoxetate cell model of the study of set 10, and its states
//! from sbmlsim-core's engine on the C target, the reference the voxels' cell models are held to.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use contracts::{CellsSpec, Coefficient, FieldSpec, Precision, SpeciesLink, Study, VolumeLink};
use sbmlsim_abi::{IntegratorSettings, Tolerance};
use sbmlsim_c::{CModel, Library};
use sbmlsim_engine::Stepper;
use serde_json::{Value, json};
use voxel::cells::{CellCompartment, CellModel};
use voxel::perfusion::{self, PerfusionSolution};
use voxel::{Device, PerfusionProblem};

use super::box_with_bead_faces;
use super::transport::field;

/// The blood's share of the tissue in the study of set 10.
pub const POROSITY: f64 = 0.15;

/// The voxels of the tissue box along x, y and z: beads at `x = 0` and `x = 5`, 64 inner voxels.
pub const BOX: [usize; 3] = [6, 4, 4];

/// The edge of a voxel of the tissue box in um.
pub const VOXEL_UM: f64 = 1000.0;

/// The tissue fractions of 64 voxels, 0.05 to 1, each a `float` (as the grid holds them).
pub fn tissue_fractions() -> Vec<f64> {
    (0..64)
        .map(|i| f64::from((0.05 + 0.95 * i as f64 / 63.0) as f32))
        .collect()
}

/// The inner voxels of `problem`, which are no bead, in the order of their index.
pub fn inner(problem: &PerfusionProblem) -> Vec<usize> {
    (0..problem.grid.len())
        .filter(|&v| problem.bead_tag[v] == 0)
        .collect()
}

/// The box of [`BOX`] voxels of [`VOXEL_UM`], the `i`-th inner voxel at the tissue fraction
/// `tissue(i)`, and its perfusion on one thread.
pub fn tissue_box(tissue: impl Fn(usize) -> f64) -> (PerfusionProblem, PerfusionSolution) {
    tissue_box_at(VOXEL_UM, tissue)
}

/// [`tissue_box`] of voxels of `voxel_um` um.
pub fn tissue_box_at(
    voxel_um: f64,
    tissue: impl Fn(usize) -> f64,
) -> (PerfusionProblem, PerfusionSolution) {
    let mut problem = box_with_bead_faces(BOX, voxel_um, 0.0, 100.0);
    for (i, v) in inner(&problem).into_iter().enumerate() {
        std::sync::Arc::make_mut(&mut problem.fractions.tissue)[v] = tissue(i) as f32;
    }
    let device = Device::Cpu { threads: 1 };
    let flow = perfusion::solve(&problem, &device, Precision::Double, 1e-10).unwrap();
    (problem, flow)
}

/// The field of the gadoxetate studies at `initial` mM which neither flows nor diffuses: every
/// voxel closed but for its cell.
pub fn still_field(initial: f64) -> FieldSpec {
    let mut still = field(initial, false, &[], 0.0);
    still.diffusion = Coefficient::Constant(0.0);
    still
}

/// The size of the compartment of the state `k` of `model` in a voxel of the tissue fraction
/// `t`: the value of a state over it is its concentration (1 for a state which is no species).
pub fn size(model: &CellModel, k: usize, t: f64) -> f64 {
    match model.compartment[k] {
        CellCompartment::Blood => POROSITY * t,
        CellCompartment::Cells => (1.0 - POROSITY) * t,
        CellCompartment::Fixed(size) => size,
        CellCompartment::None => 1.0,
    }
}

/// The cell model of `sbml`, coupling its species `S` (in `Vb`, the cells in `Vc`) to the field
/// `ged`, written into the directory `name` of the test binary `binary` under the target's
/// temporary directory. Several tests (one process each under nextest, or threads of one) load
/// the same model at once: the file is named by its content and written whole by a rename, never
/// removed, so no test sees another's half-written or removed file.
pub fn inline_model(binary: &str, name: &str, sbml: &str) -> CellModel {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("voxel-{binary}-{name}"));
    std::fs::create_dir_all(&dir).unwrap();
    let mut hasher = DefaultHasher::new();
    sbml.hash(&mut hasher);
    let file = format!("model-{:016x}.xml", hasher.finish());
    let thread = format!("{:?}", std::thread::current().id());
    let partial = dir.join(format!(
        "{file}.{}.{}",
        std::process::id(),
        thread.replace(['(', ')'], "")
    ));
    std::fs::write(&partial, sbml).unwrap();
    std::fs::rename(&partial, dir.join(&file)).unwrap();
    let (study, _) = study_cells();
    let spec = CellsSpec {
        model: file.into(),
        species: vec![SpeciesLink {
            species: "S".into(),
            field: "ged".into(),
        }],
        volumes: VolumeLink {
            blood: "Vb".into(),
            cells: "Vc".into(),
            bile: None,
        },
        parameters: Vec::new(),
        outputs: Vec::new(),
        ..study
    };
    CellModel::load(&spec, &dir).unwrap()
}

/// The cell model [`cubic`] at `c = 1e-6` of the test binary `binary`: its state `y` grows
/// without bound at the blood fraction 0.15 of a voxel of tissue after 253 min, at that of a
/// voxel of 1 % tissue (0.0015) after 1.5e-4 s.
pub fn cubic_model(binary: &str) -> CellModel {
    inline_model(binary, "cubic", &cubic(1e-6))
}

/// The cells section of the gadoxetate study of set 10 and the study's directory.
pub fn study_cells() -> (CellsSpec, PathBuf) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies/vessels/vessels_10_ged.study.json");
    let study = Study::load(&path).unwrap();
    (study.cells.unwrap(), path.parent().unwrap().to_path_buf())
}

/// The cells section of the study of set 10 of the finite elements as a study's JSON, its model
/// by its absolute path, at `rtol` 1e-6.
pub fn cells_section() -> Value {
    let (spec, study_dir) = study_cells();
    let mut cells = serde_json::to_value(&spec).unwrap();
    let model = study_dir.join(&spec.model).canonicalize().unwrap();
    cells["model"] = Value::from(model.display().to_string());
    cells["rtol"] = Value::from(1e-6);
    cells
}

/// The bolus of the extracts at the inflow tags of `mode` as a study's `voxel.inflow`: 0.5 mM
/// for 20 s, falling to 0 over the next second.
pub fn bolus(mode: &str) -> Value {
    let tags = match mode {
        "beads" => ["A_terminal", "P_terminal"],
        "trees" => ["A_root", "P_root"],
        mode => panic!("no mode {mode}"),
    };
    (tags.iter())
        .map(|tag| json!({"tag": tag, "field": "ged", "points": [[0.0, 0.5], [20.0, 0.5], [21.0, 0.0]]}))
        .collect()
}

/// The gadoxetate cell model of the study of set 10 and its SBML.
pub fn gadoxetate() -> (CellModel, String) {
    let (spec, dir) = study_cells();
    let model = CellModel::load(&spec, &dir).unwrap();
    let sbml = std::fs::read_to_string(dir.join(&spec.model)).unwrap();
    (model, sbml)
}

/// The states of the cell model `model` of the SBML `sbml` over `end_s` s from `blood` mM of the
/// coupled species in the blood at each tissue fraction of `tissue`: sbmlsim-core's engine on the
/// C target at rtol 1e-10 (one stepper per point, as `crates/cells/src/engine.rs` builds them),
/// in the order of the CUDA source's states; and its states at the start.
pub fn engine_states(
    model: &CellModel,
    sbml: &str,
    tissue: &[f64],
    blood: f64,
    end_s: f64,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let c = sbmlsim_c::generate(sbml).unwrap();
    let library = Library::build(&c.code).unwrap();
    let engine = CModel::new(library, &c.description).unwrap();
    let description = Arc::new(c.description);
    let settings = IntegratorSettings {
        relative_tolerance: 1e-10,
        absolute_tolerance: Tolerance::Scalar(1e-16),
        ..IntegratorSettings::default()
    };
    let order: Vec<usize> = model
        .source
        .state_ids
        .iter()
        .map(|id| description.states.iter().position(|s| &s.id == id).unwrap())
        .collect();
    let [blood_volume, cells_volume] = [0, 1].map(|i| model.source.parameter_ids[i].clone());
    let linked = &model.source.state_ids[model.link];
    let end = end_s / model.time_unit_s;
    let (mut starts, mut ends) = (Vec::new(), Vec::new());
    for &t in tissue {
        let changes: Vec<(String, f64)> = [
            (blood_volume.clone(), POROSITY * t),
            (cells_volume.clone(), (1.0 - POROSITY) * t),
        ]
        .into_iter()
        .chain(
            (model.source.parameter_ids[2..].iter().cloned()).zip(model.parameters.iter().copied()),
        )
        .chain([(format!("[{linked}]"), blood)])
        .collect();
        let mut stepper = Stepper::new(
            Box::new(engine.clone()),
            Arc::clone(&description),
            settings.clone(),
            &changes,
        )
        .unwrap();
        let y0 = stepper.state().to_vec();
        stepper.advance(&y0, 0.0, end).unwrap();
        starts.push(order.iter().map(|&k| y0[k]).collect());
        ends.push(order.iter().map(|&k| stepper.state()[k]).collect());
    }
    (starts, ends)
}

/// The SBML of a cell model whose state `y` grows without bound in finite time, `y' = c y^3 /
/// Vb^4` from 1, at `Vb^4 / (2 c)` min (not `y' = a y^2`, which Rodas3 steps across its pole).
/// The coupled species `S` (in `Vb`) goes into the cells (`P` in `Vc`).
pub fn cubic(c: f64) -> String {
    let math = r#"xmlns="http://www.w3.org/1998/Math/MathML""#;
    let species = |id: &str, c: &str| {
        format!(
            r#"<species id="{id}" compartment="{c}" initialConcentration="0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>"#
        )
    };
    let reference = |id: &str| {
        format!(r#"<speciesReference species="{id}" stoichiometry="1" constant="true"/>"#)
    };
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="cubic"><listOfCompartments><compartment id="Vb" size="1" constant="true"/><compartment id="Vc" size="1" constant="true"/></listOfCompartments><listOfSpecies>{}{}</listOfSpecies><listOfParameters><parameter id="k" value="1" constant="true"/><parameter id="c" value="{c:e}" constant="true"/><parameter id="y" value="1" constant="false"/></listOfParameters><listOfRules><rateRule variable="y"><math {math}><apply><divide/><apply><times/><ci>c</ci><ci>y</ci><ci>y</ci><ci>y</ci></apply><apply><times/><ci>Vb</ci><ci>Vb</ci><ci>Vb</ci><ci>Vb</ci></apply></apply></math></rateRule></listOfRules><listOfReactions><reaction id="uptake" reversible="false"><listOfReactants>{}</listOfReactants><listOfProducts>{}</listOfProducts><kineticLaw><math {math}><apply><times/><ci>k</ci><ci>S</ci></apply></math></kineticLaw></reaction></listOfReactions></model></sbml>"#,
        species("S", "Vb"),
        species("P", "Vc"),
        reference("S"),
        reference("P"),
    )
}
