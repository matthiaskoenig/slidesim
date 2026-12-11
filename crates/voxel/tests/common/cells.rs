//! Helpers of the cell tests: the gadoxetate cell model of the study of set 10, and its states
//! from sbmlsim-core's engine on the C target, the reference the voxels' cell models are held to.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use contracts::{
    CellsSpec, Coefficient, FieldSpec, PERFUSION_RTOL, Precision, SpeciesLink, Study, VolumeLink,
};
use sbmlsim_abi::{IntegratorSettings, Tolerance};
use sbmlsim_c::{CModel, Library};
use sbmlsim_engine::Stepper;
use serde_json::{Value, json};
use voxel::cells::{CellModel, PhaseShares};
use voxel::fractions::tissue_of;
use voxel::perfusion::{self, PerfusionSolution};
use voxel::{Device, PerfusionProblem};

use super::box_with_bead_faces;
use super::transport::field;

/// The blood's share of the tissue in the study of set 10.
pub const POROSITY: f64 = 0.15;

/// The shares of the tissue's phases of the study of set 10: its blood, no bile.
pub const SHARES: PhaseShares = PhaseShares {
    blood: POROSITY,
    bile: 0.0,
};

/// The voxels of the tissue box along x, y and z: beads at `x = 0` and `x = 5`, 64 inner voxels.
pub const BOX: [usize; 3] = [6, 4, 4];

/// The edge of a voxel of the tissue box in um.
pub const VOXEL_UM: f64 = 1000.0;

/// The tissue fractions of 64 voxels, about 0.05 to 1, each a multiple of 1/64 as the grid's
/// fractions are ([`voxel::Fractions`]): the samples of 64 nearest `0.05 + 0.95 i / 63`.
pub fn tissue_fractions() -> Vec<f64> {
    (0..64)
        .map(|i| {
            let samples = (64.0 * (0.05 + 0.95 * i as f64 / 63.0)).round() as u8;
            f64::from(tissue_of(64 - samples))
        })
        .collect()
}

/// The inner voxels of `problem`, which are not held, in the order of their index.
pub fn inner(problem: &PerfusionProblem) -> Vec<usize> {
    (0..problem.grid.len())
        .filter(|&v| problem.held_tag[v] == 0)
        .collect()
}

/// The box of [`BOX`] voxels of [`VOXEL_UM`], the `i`-th inner voxel at the tissue fraction
/// `tissue(i)` (a multiple of 1/64, [`voxel::Fractions`]), and its perfusion on one thread.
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
        let samples = (64.0 * (1.0 - tissue(i))).round() as u8;
        assert_eq!(
            f64::from(tissue_of(samples)),
            tissue(i),
            "a multiple of 1/64"
        );
        voxel::testing::set_lumen_samples(&mut problem.fractions, v, samples);
    }
    let device = Device::Cpu { threads: 1 };
    let flow = perfusion::solve(&problem, &device, Precision::Double, PERFUSION_RTOL).unwrap();
    (problem, flow)
}

/// The field of the gadoxetate studies at `initial` mM which neither flows nor diffuses: every
/// voxel closed but for its cell.
pub fn still_field(initial: f64) -> FieldSpec {
    let mut still = field(initial, false, &[], 0.0);
    still.diffusion = Coefficient::Constant(0.0);
    still
}

/// The bile's share of the tissue of the tests with a bile link, the default `bile.fraction`.
pub const BILE: f64 = 0.005;

/// The shares of the tissue's phases with a bile link: the blood of the study of set 10 and the
/// bile [`BILE`].
pub const BILE_SHARES: PhaseShares = PhaseShares {
    blood: POROSITY,
    bile: BILE,
};

/// `problem` as the problem of the bile phase, its bile `fraction` [`BILE`] (the other keys their
/// defaults), on the same tissue: a closed box's bile, whose field neither flows nor diffuses.
pub fn bile_of(problem: &PerfusionProblem) -> PerfusionProblem {
    let mut bile = problem.clone();
    bile.phase = contracts::Phase::Bile;
    bile.bile = Some(serde_json::from_value(json!({ "fraction": BILE, "k": 1.0 })).unwrap());
    bile
}

/// The bile's field `ged_bile` ([`super::bile::bile_field`]) at `initial` mM which neither flows
/// nor diffuses.
pub fn still_bile(initial: f64) -> FieldSpec {
    let mut still = super::bile::bile_field(initial);
    still.advection = false;
    still.diffusion = Coefficient::Constant(0.0);
    still
}

/// The size of the compartment of the state `k` of `model` in a voxel of [`VOXEL_UM`] of the
/// tissue fraction `t` and the phases [`SHARES`], in units of the voxel's volume
/// ([`voxel::cells::size`]): the value of a state over it is its concentration (1 for a state
/// which is no species).
pub fn size(model: &CellModel, k: usize, t: f64) -> f64 {
    voxel::cells::size(model, SHARES, k, t, VOXEL_UM.powi(3))
}

/// The cell model of `sbml`, coupling its species `S` (in `Vb`, the cells in `Vc`) to the field
/// `ged`, written into the directory `name` of the test binary `binary` under the target's
/// temporary directory ([`inline_model_linking`]).
pub fn inline_model(binary: &str, name: &str, sbml: &str) -> CellModel {
    inline_model_linking(binary, name, sbml, &[("S", "ged")], &fields(), None)
}

/// The cell model of `sbml`, its blood `Vb`, its cells `Vc` and its bile the compartment `bile`
/// where given, coupling each species of `links` to its field (a species and the id of one of
/// `fields`), written into the directory `name` of the test binary `binary` under the target's
/// temporary directory. Several tests (one process each under nextest, or threads of one) load
/// the same model at once: the file is named by its content and written whole by a rename, never
/// removed, so no test sees another's half-written or removed file.
pub fn inline_model_linking(
    binary: &str,
    name: &str,
    sbml: &str,
    links: &[(&str, &str)],
    fields: &[FieldSpec],
    bile: Option<&str>,
) -> CellModel {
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
        species: (links.iter())
            .map(|&(species, field)| SpeciesLink {
                species: species.into(),
                field: field.into(),
            })
            .collect(),
        volumes: VolumeLink {
            blood: "Vb".into(),
            cells: "Vc".into(),
            bile: bile.map(String::from),
        },
        parameters: Vec::new(),
        outputs: Vec::new(),
        ..study
    };
    CellModel::load(&spec, fields, &dir).unwrap()
}

/// The SBML of a cell model whose linked species `S` (in `Vb`) decays at `k Vb [S]`, `k` 0.5 per
/// min, the hepatocytes `Vc` empty: `S` is in no conservation law.
pub fn decaying() -> String {
    let math = r#"xmlns="http://www.w3.org/1998/Math/MathML""#;
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="decay"><listOfCompartments><compartment id="Vb" size="1" constant="true"/><compartment id="Vc" size="1" constant="true"/></listOfCompartments><listOfSpecies><species id="S" compartment="Vb" initialConcentration="0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/></listOfSpecies><listOfParameters><parameter id="k" value="0.5" constant="true"/></listOfParameters><listOfReactions><reaction id="decay" reversible="false"><listOfReactants><speciesReference species="S" stoichiometry="1" constant="true"/></listOfReactants><kineticLaw><math {math}><apply><times/><ci>k</ci><ci>Vb</ci><ci>S</ci></apply></math></kineticLaw></reaction></listOfReactions></model></sbml>"#
    )
}

/// The SBML of a cell model of two independent conservation laws: its species `S` and `Q` of the
/// blood (`Vb`) go into the cells (`Vc`) as `Sc` at `k Vb [S]` and as `Qc` at `2 k Vb [Q]`, `k` 1
/// per min, so `S + Sc` and `Q + Qc` are conserved, each closed by its blood's link
/// ([`independent_laws`]).
pub fn two_laws() -> String {
    independent_laws(&["S", "Q"])
}

/// The SBML of a cell model of one independent conservation law per id of `ids`: its species
/// `<id>` of the blood (`Vb`) goes into the cells (`Vc`) as `<id>c` at `(i + 1) k Vb [<id>]` for
/// the i-th id, `k` 1 per min, so each `<id> + <id>c` is conserved, closed by its blood's link.
pub fn independent_laws(ids: &[&str]) -> String {
    let math = r#"xmlns="http://www.w3.org/1998/Math/MathML""#;
    let species = |id: &str, c: &str| {
        format!(
            r#"<species id="{id}" compartment="{c}" initialConcentration="0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>"#
        )
    };
    let reaction = |id: &str, k: &str| {
        format!(
            r#"<reaction id="{id}_in" reversible="false"><listOfReactants><speciesReference species="{id}" stoichiometry="1" constant="true"/></listOfReactants><listOfProducts><speciesReference species="{id}c" stoichiometry="1" constant="true"/></listOfProducts><kineticLaw><math {math}><apply><times/><ci>{k}</ci><ci>Vb</ci><ci>{id}</ci></apply></math></kineticLaw></reaction>"#
        )
    };
    let mut all_species = String::new();
    let mut parameters = String::new();
    let mut reactions = String::new();
    for (i, id) in ids.iter().enumerate() {
        all_species += &species(id, "Vb");
        all_species += &species(&format!("{id}c"), "Vc");
        let k = if i == 0 {
            "k".to_string()
        } else {
            format!("k{}", i + 1)
        };
        parameters += &format!(r#"<parameter id="{k}" value="{}" constant="true"/>"#, i + 1);
        reactions += &reaction(id, &k);
    }
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="independent_laws"><listOfCompartments><compartment id="Vb" size="1" constant="true"/><compartment id="Vc" size="1" constant="true"/></listOfCompartments><listOfSpecies>{all_species}</listOfSpecies><listOfParameters>{parameters}</listOfParameters><listOfReactions>{reactions}</listOfReactions></model></sbml>"#
    )
}

/// The cell model [`independent_laws`] of `ids` of the test binary `binary`, each species linked
/// to the field of its id, of the blood (porosity 0.15).
pub fn independent_laws_model(binary: &str, ids: &[&str]) -> CellModel {
    let named = |id: &str| FieldSpec {
        id: id.into(),
        ..field(0.0, false, &[], 0.0)
    };
    let fields: Vec<FieldSpec> = ids.iter().map(|id| named(id)).collect();
    let links: Vec<(&str, &str)> = ids.iter().map(|&id| (id, id)).collect();
    let name = format!("laws_{}", ids.join("_"));
    inline_model_linking(binary, &name, &independent_laws(ids), &links, &fields, None)
}

/// The SBML of a cell model of two species of the bile (`Vbi`): the blood's `S` (`Vb`) goes into
/// the bile as `B1` at `k Vb [S]`, so `S + B1` is a law closed by the blood's link, and `B2` decays
/// at `k Vbi [B2]`, in no law; `k` 1 per min, the cells `Vc` empty.
pub fn two_biles() -> String {
    let math = r#"xmlns="http://www.w3.org/1998/Math/MathML""#;
    let species = |id: &str, c: &str| {
        format!(
            r#"<species id="{id}" compartment="{c}" initialConcentration="0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>"#
        )
    };
    let reference = |id: &str| {
        format!(r#"<speciesReference species="{id}" stoichiometry="1" constant="true"/>"#)
    };
    let rate = |c: &str, id: &str| {
        format!(
            r#"<kineticLaw><math {math}><apply><times/><ci>k</ci><ci>{c}</ci><ci>{id}</ci></apply></math></kineticLaw>"#
        )
    };
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="two_biles"><listOfCompartments><compartment id="Vb" size="1" constant="true"/><compartment id="Vc" size="1" constant="true"/><compartment id="Vbi" size="1" constant="true"/></listOfCompartments><listOfSpecies>{}{}{}</listOfSpecies><listOfParameters><parameter id="k" value="1" constant="true"/></listOfParameters><listOfReactions><reaction id="excretion" reversible="false"><listOfReactants>{}</listOfReactants><listOfProducts>{}</listOfProducts>{}</reaction><reaction id="decay" reversible="false"><listOfReactants>{}</listOfReactants>{}</reaction></listOfReactions></model></sbml>"#,
        species("S", "Vb"),
        species("B1", "Vbi"),
        species("B2", "Vbi"),
        reference("S"),
        reference("B1"),
        rate("Vb", "S"),
        reference("B2"),
        rate("Vbi", "B2"),
    )
}

/// The bile's fields `B1` and `B2` of [`two_biles`] ([`super::bile::bile_field`] of these ids) at
/// `initial` mM which neither flow nor diffuse.
pub fn two_bile_fields(initial: f64) -> [FieldSpec; 2] {
    ["B1", "B2"].map(|id| FieldSpec {
        id: id.into(),
        ..still_bile(initial)
    })
}

/// The cell model [`two_biles`] of the test binary `binary`: `S` linked to the blood's field
/// `ged`, `B1` and `B2` to the bile's fields of their ids ([`two_bile_fields`]), its bile `Vbi`.
pub fn two_biles_model(binary: &str) -> CellModel {
    let mut fields = vec![field(0.0, false, &[], 0.0)];
    fields.extend(two_bile_fields(0.0));
    let links = [("S", "ged"), ("B1", "B1"), ("B2", "B2")];
    inline_model_linking(
        binary,
        "two_biles",
        &two_biles(),
        &links,
        &fields,
        Some("Vbi"),
    )
}

/// The fields of [`two_laws`]'s links: `S` and `Q` of the blood phase, the blood's field of the
/// study of set 10 ([`field`], porosity 0.15) of these ids at `s` and `q` mM.
pub fn two_law_fields(s: f64, q: f64) -> Vec<FieldSpec> {
    let named = |id: &str, initial: f64| FieldSpec {
        id: id.into(),
        ..field(initial, false, &[], 0.0)
    };
    vec![named("S", s), named("Q", q)]
}

/// The cell model [`two_laws`] of the test binary `binary`, `S` linked to the field `S` and `Q`
/// to `Q` ([`two_law_fields`]).
pub fn two_laws_model(binary: &str) -> CellModel {
    let fields = two_law_fields(0.0, 0.0);
    inline_model_linking(
        binary,
        "two_laws",
        &two_laws(),
        &[("S", "S"), ("Q", "Q")],
        &fields,
        None,
    )
}

/// The SBML of a cell model of the law `2 S + 2 Sc + P`: the blood's `S` (`Vb`) goes into the
/// cells (`Vc`) as `Sc` at `k Vb [S]`, which the cells turn into two `P` of the blood at
/// `k Vc [Sc]`, `k` 1 per min; the law is closed by `S`'s link, `P` holds twice its amount.
pub fn doubling() -> String {
    let math = r#"xmlns="http://www.w3.org/1998/Math/MathML""#;
    let species = |id: &str, c: &str| {
        format!(
            r#"<species id="{id}" compartment="{c}" initialConcentration="0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>"#
        )
    };
    let reference = |id: &str, n: u32| {
        format!(r#"<speciesReference species="{id}" stoichiometry="{n}" constant="true"/>"#)
    };
    let rate = |c: &str, id: &str| {
        format!(
            r#"<kineticLaw><math {math}><apply><times/><ci>k</ci><ci>{c}</ci><ci>{id}</ci></apply></math></kineticLaw>"#
        )
    };
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="doubling"><listOfCompartments><compartment id="Vb" size="1" constant="true"/><compartment id="Vc" size="1" constant="true"/></listOfCompartments><listOfSpecies>{}{}{}</listOfSpecies><listOfParameters><parameter id="k" value="1" constant="true"/></listOfParameters><listOfReactions><reaction id="uptake" reversible="false"><listOfReactants>{}</listOfReactants><listOfProducts>{}</listOfProducts>{}</reaction><reaction id="split" reversible="false"><listOfReactants>{}</listOfReactants><listOfProducts>{}</listOfProducts>{}</reaction></listOfReactions></model></sbml>"#,
        species("S", "Vb"),
        species("Sc", "Vc"),
        species("P", "Vb"),
        reference("S", 1),
        reference("Sc", 1),
        rate("Vb", "S"),
        reference("Sc", 1),
        reference("P", 2),
        rate("Vc", "Sc"),
    )
}

/// The cell model [`doubling`] of the test binary `binary`, `S` linked to the field `S` and `P`
/// to `P`, fields of the blood (porosity 0.15).
pub fn doubling_model(binary: &str) -> CellModel {
    let named = |id: &str| FieldSpec {
        id: id.into(),
        ..field(0.0, false, &[], 0.0)
    };
    inline_model_linking(
        binary,
        "doubling",
        &doubling(),
        &[("S", "S"), ("P", "P")],
        &[named("S"), named("P")],
        None,
    )
}

/// The cell model [`decaying`] of the test binary `binary`, `S` linked to the field `ged`: a link
/// in no law.
pub fn decaying_model(binary: &str) -> CellModel {
    inline_model(binary, "decaying", &decaying())
}

/// The cell model [`cubic`] at `c = 1e-6` of the test binary `binary`: its state `y` grows
/// without bound in a voxel of 0.5 mM of blood after 4.7e5 min, in one of [`CUBIC_FAILING`] mM
/// after 3e-5 s.
pub fn cubic_model(binary: &str) -> CellModel {
    inline_model(binary, "cubic", &cubic(1e-6))
}

/// The blood's concentration in mM of a voxel in which [`cubic_model`] fails within a split step.
pub const CUBIC_FAILING: f64 = 1000.0;

/// The fields the cells of the tests link to: the blood's field `ged` of the study of set 10 and
/// the bile's field `ged_bile` ([`super::bile::bile_field`]).
pub fn fields() -> Vec<FieldSpec> {
    vec![field(0.0, false, &[], 0.0), super::bile::bile_field(0.0)]
}

/// The cells section of the study of set 10 with the gadoxetate model of the bile phase linked
/// to the blood's field `ged` and the bile's field `ged_bile` ([`fields`]): `ged_ext` and
/// `ged_bi`, and the study's directory.
pub fn two_links() -> (CellsSpec, PathBuf) {
    let (spec, dir) = bile_cells();
    let species = vec![
        SpeciesLink {
            species: "ged_ext".into(),
            field: "ged".into(),
        },
        SpeciesLink {
            species: "ged_bi".into(),
            field: "ged_bile".into(),
        },
    ];
    (CellsSpec { species, ..spec }, dir)
}

/// The fields of the SPT model's links: `S` and `P` of the blood phase, the blood's field of the
/// study of set 10 ([`field`], porosity 0.15) of these ids at `s` and `p` mM.
pub fn spt_fields(s: f64, p: f64) -> Vec<FieldSpec> {
    let named = |id: &str, initial: f64| FieldSpec {
        id: id.into(),
        ..field(initial, false, &[], 0.0)
    };
    vec![named("S", s), named("P", p)]
}

/// The cells section of the study of set 10 with the SPT model of the lobule studies
/// (`testdata/models/spt_liver_cell.xml`): `S_ext` linked to the field `S` and `P_ext` to `P`
/// ([`spt_fields`]), the plasma `Vext` the voxel's blood and the liver `Vli` its hepatocytes,
/// `pattern` 7 and `protein_ext` 1; and the study's directory.
pub fn spt_cells() -> (CellsSpec, PathBuf) {
    let (spec, dir) = study_cells();
    let link = |species: &str, field: &str| SpeciesLink {
        species: species.into(),
        field: field.into(),
    };
    let parameter = |id: &str, value: f64| contracts::CellParameter {
        id: id.into(),
        value: Coefficient::Constant(value),
        replace: None,
    };
    let spec = CellsSpec {
        model: PathBuf::from("../../models/spt_liver_cell.xml"),
        species: vec![link("S_ext", "S"), link("P_ext", "P")],
        volumes: VolumeLink {
            blood: "Vext".into(),
            cells: "Vli".into(),
            bile: None,
        },
        parameters: vec![parameter("pattern", 7.0), parameter("protein_ext", 1.0)],
        outputs: Vec::new(),
        ..spec
    };
    (spec, dir)
}

/// The SPT model of the lobule studies ([`spt_cells`]) with the model's constants `set` (id,
/// value) set by the study: `S_ext` linked to the field `S`, `P_ext` to `P`, both of the blood
/// and in one law, which `S_ext` closes.
pub fn spt_model_with(set: &[(&str, f64)]) -> CellModel {
    let (mut spec, dir) = spt_cells();
    for &(id, value) in set {
        spec.parameters.push(contracts::CellParameter {
            id: id.into(),
            value: Coefficient::Constant(value),
            replace: None,
        });
    }
    CellModel::load(&spec, &spt_fields(5.0, 0.0), &dir).unwrap()
}

/// The cells section of the gadoxetate study of set 10 and the study's directory.
pub fn study_cells() -> (CellsSpec, PathBuf) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies/vessels/vessels_10_ged.study.json");
    let study = Study::load(&path).unwrap();
    (study.cells.unwrap(), path.parent().unwrap().to_path_buf())
}

/// The cells section of the study of set 10 with the gadoxetate model of the bile phase
/// (`gdeobdtpa_liver_bile.xml`, generated by `scripts/models/bile_variant.py`), its bile
/// compartment `Vbi` the voxel's bile (`volumes.bile`), and the study's directory.
pub fn bile_cells() -> (CellsSpec, PathBuf) {
    let (spec, dir) = study_cells();
    let spec = CellsSpec {
        model: PathBuf::from("../../models/gdeobdtpa_liver_bile.xml"),
        volumes: VolumeLink {
            bile: Some("Vbi".into()),
            ..spec.volumes
        },
        ..spec
    };
    (spec, dir)
}

/// The shipped study of set 10 in `mode` at 1000 um with the SPT cells of the lobule studies
/// ([`spt_cells`]) in split steps of `split` s, its fields `S` and `P` the shipped field's, their
/// blood entering at its inflow tags (A_terminal and P_terminal with beads, A_root and P_root
/// with trees) at 5 and 0 mM, from 0 to `end` s at the step `dt` s with outputs at 0 and `end`,
/// curves every `curve` s, in `precision` (the cells at rtol 1e-4 in single, the least single
/// precision takes), written into `dir`.
pub fn spt_study(
    dir: &Path,
    mode: &str,
    end: f64,
    dt: f64,
    split: f64,
    curve: f64,
    precision: Precision,
) -> PathBuf {
    let (spec, study_dir) = spt_cells();
    let model = study_dir.join(&spec.model).canonicalize().unwrap();
    super::studies::shipped_study(dir, mode, 1000.0, |study| {
        let mut cells = serde_json::to_value(&spec).unwrap();
        cells["model"] = Value::from(model.display().to_string());
        cells["split_step"] = Value::from(split);
        if precision == Precision::Single {
            cells["rtol"] = Value::from(1e-4);
        }
        study["cells"] = cells;
        // The shipped field, its blood entering at A_terminal and P_terminal at `inflow` mM.
        let field = |id: &str, inflow: f64| {
            let mut field = study["fields"][0].clone();
            field["id"] = Value::from(id);
            for boundary in field["boundaries"].as_array_mut().unwrap() {
                boundary["dirichlet"] = Value::from(inflow);
            }
            field
        };
        study["fields"] = json!([field("S", 5.0), field("P", 0.0)]);
        study["time"]["dt"] = Value::from(dt);
        study["time"]["end"] = Value::from(end);
        study["time"]["outputs"] = json!([0.0, end]);
        study["voxel"] = json!({"precision": precision, "curve_dt": curve});
    })
}

/// The shipped study of set 10 beads at 1000 um, its field `ged` linked to the species `S` of
/// [`decaying`] (written into `dir` as `decay.xml`), which decays in the blood and is in no law,
/// in split steps of 5 s, from 0 to 60 s at the step 0.25 s with outputs at 0 and 60 s, curves
/// every 5 s, in `precision` (the cells at rtol 1e-4 in single), written into `dir`.
pub fn decay_study(dir: &Path, precision: Precision) -> PathBuf {
    std::fs::write(dir.join("decay.xml"), decaying()).unwrap();
    let model = dir.join("decay.xml");
    super::studies::shipped_study(dir, "beads", 1000.0, |study| {
        let mut cells = cells_section();
        cells["model"] = Value::from(model.display().to_string());
        cells["species"] = json!([{"species": "S", "field": "ged"}]);
        cells["volumes"] = json!({"blood": "Vb", "cells": "Vc"});
        cells["parameters"] = json!([]);
        cells["outputs"] = json!([]);
        cells["split_step"] = Value::from(5.0);
        if precision == Precision::Single {
            cells["rtol"] = Value::from(1e-4);
        }
        study["cells"] = cells;
        study["time"]["dt"] = Value::from(0.25);
        study["time"]["end"] = Value::from(60.0);
        study["time"]["outputs"] = json!([0.0, 60.0]);
        study["voxel"] = json!({"precision": precision, "curve_dt": 5.0});
    })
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
    let model = CellModel::load(&spec, &fields(), &dir).unwrap();
    let sbml = std::fs::read_to_string(dir.join(&spec.model)).unwrap();
    (model, sbml)
}

/// The states of the cell model `model` of the SBML `sbml` over `end_s` s from `blood` mM of the
/// coupled species in the blood at each tissue fraction of `tissue` of a voxel of [`VOXEL_UM`]
/// and the phases [`SHARES`] (the model's point parameters, [`CellModel::point`]):
/// sbmlsim-core's engine on the C target at rtol 1e-10 (one stepper per point, as
/// `crates/cells/src/engine.rs` builds them), in the order of the CUDA source's states; and its
/// states at the start.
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
    let linked = &model.source.state_ids[model.links[0].state];
    let end = end_s / model.time_unit_s;
    let (mut starts, mut ends) = (Vec::new(), Vec::new());
    for &t in tissue {
        let changes: Vec<(String, f64)> = (model.source.parameter_ids.iter().cloned())
            .zip(model.point(SHARES, t, VOXEL_UM.powi(3), &[]))
            .chain([(format!("[{linked}]"), blood)])
            .collect();
        let mut stepper = Stepper::new(
            Box::new(engine.clone()),
            Arc::clone(&description),
            settings.clone(),
            &changes,
            None,
        )
        .unwrap();
        let y0 = stepper.state().to_vec();
        stepper.advance(&y0, 0.0, end).unwrap();
        starts.push(order.iter().map(|&k| y0[k]).collect());
        ends.push(order.iter().map(|&k| stepper.state()[k]).collect());
    }
    (starts, ends)
}

/// The SBML of a cell model whose state `y` grows without bound in finite time, `y' = c y^3 (1 +
/// [S]^4)` from 1, at `1 / (2 c (1 + [S]^4))` min (not `y' = a y^2`, which Rodas3 steps across its
/// pole): the sooner the more of the coupled species `S` (in `Vb`) the voxel's blood holds, which
/// goes into the cells (`P` in `Vc`) at the rate `k Vb [S]`. Every rate is homogeneous of degree 1
/// in the compartments and the amounts, as [`CellModel::load`] requires: `y` follows a
/// concentration, which is the same in a voxel of any tissue fraction or size.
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
        r#"<?xml version="1.0" encoding="UTF-8"?><sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="cubic"><listOfCompartments><compartment id="Vb" size="1" constant="true"/><compartment id="Vc" size="1" constant="true"/></listOfCompartments><listOfSpecies>{}{}</listOfSpecies><listOfParameters><parameter id="k" value="1" constant="true"/><parameter id="c" value="{c:e}" constant="true"/><parameter id="y" value="1" constant="false"/></listOfParameters><listOfRules><rateRule variable="y"><math {math}><apply><times/><ci>c</ci><ci>y</ci><ci>y</ci><ci>y</ci><apply><plus/><cn>1</cn><apply><power/><ci>S</ci><cn>4</cn></apply></apply></apply></math></rateRule></listOfRules><listOfReactions><reaction id="uptake" reversible="false"><listOfReactants>{}</listOfReactants><listOfProducts>{}</listOfProducts><kineticLaw><math {math}><apply><times/><ci>k</ci><ci>Vb</ci><ci>S</ci></apply></math></kineticLaw></reaction></listOfReactions></model></sbml>"#,
        species("S", "Vb"),
        species("P", "Vc"),
        reference("S"),
        reference("P"),
    )
}
