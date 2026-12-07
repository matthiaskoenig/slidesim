//! Helpers of the cell tests: the gadoxetate cell model of the study of set 10, and its states
//! from sbmlsim-core's engine on the C target, the reference the voxels' cell models are held to.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use contracts::{CellsSpec, Study};
use sbmlsim_abi::{IntegratorSettings, Tolerance};
use sbmlsim_c::{CModel, Library};
use sbmlsim_engine::Stepper;
use voxel::cells::CellModel;

/// The blood's share of the tissue in the study of set 10.
pub const POROSITY: f64 = 0.15;

/// The cells section of the gadoxetate study of set 10 and the study's directory.
pub fn study_cells() -> (CellsSpec, PathBuf) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies/vessels/vessels_10_ged.study.json");
    let study = Study::load(&path).unwrap();
    (study.cells.unwrap(), path.parent().unwrap().to_path_buf())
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
