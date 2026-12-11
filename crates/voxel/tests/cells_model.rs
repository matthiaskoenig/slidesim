//! The cell model of a voxel run ([`voxel::cells::CellModel`]): the gadoxetate model of the
//! study of set 10 with its coupled species, its conservation laws and the compartments of its
//! states; the host build of its CUDA source (sbmlsim-core's Rodas3 per point) against
//! sbmlsim-core's engine on the C target, in double and in float; and the models the voxel
//! engine refuses.

mod common;

use std::path::PathBuf;

use common::cells::{
    SHARES, VOXEL_UM, bile_cells, engine_states, fields, gadoxetate, size, spt_cells, spt_fields,
    study_cells, two_links,
};
use contracts::{CellParameter, CellsSpec, Coefficient, Phase, SpeciesLink, VolumeLink};
use voxel::VoxelError;
use voxel::cells::coupling::CellReal;
use voxel::cells::{
    CELL_MAX_STEPS, CellCompartment, CellInitial, CellLaw, CellLink, CellModel, LITRES_PER_UM3,
    PhaseShares, physical,
};

#[test]
fn the_gadoxetate_model_couples_ged_ext_with_ged_and_ged_lumen_and_holds_ged_bi_in_a_law_of_its_own()
 {
    let (spec, dir) = study_cells();
    let model = CellModel::load(&spec, &fields(), &dir).unwrap();
    let ids = &model.source.state_ids;
    let state = |id: &str| ids.iter().position(|s| s == id).unwrap();
    let mut sorted = ids.clone();
    sorted.sort();
    assert_eq!(sorted, ["ged", "ged_bi", "ged_ext", "ged_lumen", "tsim"]);
    assert_eq!(
        model.links,
        [CellLink {
            state: state("ged_ext"),
            field: "ged".into(),
            phase: Phase::Blood,
            law: Some(0),
        }]
    );
    // The law holding ged_ext is that of the three species ged_ext, ged and ged_lumen, which
    // ged_ext closes: the bile excretion GEDBIEX runs at the rate of GEDEX, which carries ged into
    // the bile, so ged_bi is constant and a law of its own, of no link. The four species together
    // are the sum of the two.
    let mut law = vec![
        (state("ged_ext"), 1.0),
        (state("ged"), 1.0),
        (state("ged_lumen"), 1.0),
    ];
    law.sort_by_key(|&(k, _)| k);
    assert_eq!(
        model.laws,
        [
            CellLaw {
                states: law,
                closing: Some(0),
            },
            CellLaw {
                states: vec![(state("ged_bi"), 1.0)],
                closing: None,
            },
        ]
    );
    assert!(model.closes(0));
    assert_eq!(model.link_weight(0), 1.0);
    let mut stored: Vec<&str> = model.stored.iter().map(|&k| ids[k].as_str()).collect();
    assert!(model.stored.windows(2).all(|w| w[0] < w[1]), "{stored:?}");
    stored.sort();
    assert_eq!(stored, ["ged", "ged_bi", "ged_lumen", "tsim"]);
    for (k, id) in ids.iter().enumerate() {
        assert_eq!(model.species[k], id != "tsim", "{id}");
    }
    assert_eq!(model.compartment[state("ged")], CellCompartment::Cells);
    assert_eq!(model.compartment[state("ged_ext")], CellCompartment::Blood);
    assert_eq!(
        model.compartment[state("ged_bi")],
        CellCompartment::Fixed(1.0)
    );
    // Vlumen is constant="false" in the model, but no rule changes it.
    assert_eq!(
        model.compartment[state("ged_lumen")],
        CellCompartment::Fixed(0.1)
    );
    assert_eq!(model.compartment[state("tsim")], CellCompartment::None);
    // The compartments of a fixed size are point parameters after the voxel's phases, at the
    // model's litres.
    assert!(!model.bile);
    assert_eq!(model.fixed, [1.0, 0.1]);
    for (k, id) in ids.iter().enumerate() {
        let expected = match id.as_str() {
            "tsim" => CellInitial::Value(0.0),
            _ => CellInitial::Concentration(0.0),
        };
        assert_eq!(model.initial[k], expected, "{id}");
    }
    assert_eq!(
        model.source.parameter_ids,
        ["Vext", "Vli", "Vbi", "Vlumen", "f_metabolism"]
    );
    assert_eq!(
        model.parameters,
        [voxel::cells::CellParameterValue::Constant(1.0)]
    );
    assert_eq!(
        (model.time_unit_s, model.rtol, model.atol),
        (60.0, 1e-6, 1e-9)
    );
}

/// `<prefix>rodas3_point` of a host build with `REAL` `R`, as the source declares it.
type Rodas3Point<R> =
    unsafe extern "C" fn(i64, i64, R, R, *mut R, *const R, *mut R, *mut i32, *mut i32, R, R, i32);

/// The tissue fractions of the 64 points, 0.05 to 1.
fn tissue_fractions() -> Vec<f64> {
    (0..64).map(|i| 0.05 + 0.95 * i as f64 / 63.0).collect()
}

/// The start of a point of the CUDA source at the tissue fraction `t` of a voxel of
/// [`VOXEL_UM`]: each state from its [`CellInitial`] in its compartment of the voxel, ged_ext at
/// 0.5 mM in the blood.
fn cuda_start(model: &CellModel, t: f64) -> Vec<f64> {
    (0..model.source.state_ids.len())
        .map(|k| match (k == model.links[0].state, model.initial[k]) {
            (true, _) => 0.5 * size(model, k, t),
            (false, CellInitial::Concentration(c)) => c * size(model, k, t),
            (false, CellInitial::Value(v)) => v,
        })
        .collect()
}

/// The worst difference of the host build in `R` at `rtol` (the study's `atol` as a
/// concentration, [`CellModel::integration_atol`]) from the engine over 30 min in split steps of
/// 5 s, each point's step kept from one to the next, the compartments in units of the voxel's
/// volume ([`CellModel::point`]): per state, the largest difference over the points relative to
/// the state's largest value there.
fn worst_against_the_engine<R: CellReal>(rtol: f64) -> f64 {
    let (model, sbml) = gadoxetate();
    // The states of the gadoxetate model after 30 min from 0.5 mM of ged_ext in the blood at
    // each tissue fraction.
    let (starts, ends) = engine_states(&model, &sbml, &tissue_fractions(), 0.5, 1800.0);
    let library = model.host_library(R::PRECISION).unwrap();
    // SAFETY: the signature the source writes for the per-point entry with `REAL` `R`, the
    // library built with it
    let point: Rodas3Point<R> = unsafe { library.symbol(&model.source.point_function).unwrap() };
    let n = model.source.state_ids.len();
    let mut cuda = Vec::new();
    for (i, t) in tissue_fractions().into_iter().enumerate() {
        let start = cuda_start(&model, t);
        for k in 0..n {
            let scale = starts[i][k].abs().max(f64::MIN_POSITIVE);
            assert!(
                (start[k] - starts[i][k]).abs() <= 1e-15 * scale,
                "point {i}, {}: the start {} is not the engine's {}",
                model.source.state_ids[k],
                start[k],
                starts[i][k]
            );
        }
        let mut y: Vec<R> = start.iter().map(|&v| R::of(v)).collect();
        let p: Vec<R> = (model.point(SHARES, t, VOXEL_UM.powi(3), &[]))
            .map(R::of)
            .collect();
        let (mut h, mut status, mut steps) = ([R::default()], [0i32], [0i32; 2]);
        for s in 0..360 {
            let (t0, t1) = (5.0 * s as f64, 5.0 * (s + 1) as f64);
            // SAFETY: the arrays of one point, of the sizes of the source
            unsafe {
                point(
                    0,
                    1,
                    R::of(t0 / model.time_unit_s),
                    R::of(t1 / model.time_unit_s),
                    y.as_mut_ptr(),
                    p.as_ptr(),
                    h.as_mut_ptr(),
                    status.as_mut_ptr(),
                    steps.as_mut_ptr(),
                    R::of(rtol),
                    R::of(model.integration_atol(SHARES)),
                    CELL_MAX_STEPS,
                );
            }
            assert_eq!(status, [0], "point {i} from {t0} s to {t1} s");
        }
        cuda.push(y.iter().map(|&v| v.into()).collect::<Vec<f64>>());
    }
    let mut worst = (0.0f64, String::new());
    for k in 0..n {
        let scale = ends.iter().map(|e| e[k].abs()).fold(0.0, f64::max);
        let difference = (0..ends.len())
            .map(|i| (cuda[i][k] - ends[i][k]).abs())
            .fold(0.0, f64::max);
        let relative = match (difference, scale) {
            (0.0, _) => 0.0,
            (_, 0.0) => f64::INFINITY,
            _ => difference / scale,
        };
        eprintln!(
            "{}: largest {scale:.6e}, worst relative difference {relative:.3e}",
            model.source.state_ids[k]
        );
        if relative >= worst.0 {
            worst = (relative, model.source.state_ids[k].clone());
        }
    }
    eprintln!("worst: {:.3e} ({})", worst.0, worst.1);
    worst.0
}

#[test]
fn the_cuda_target_follows_the_engine_in_double() {
    let worst = worst_against_the_engine::<f64>(1e-6);
    assert!(worst <= 1e-5, "{worst:e}");
}

#[test]
fn the_cuda_target_follows_the_engine_in_float() {
    let worst = worst_against_the_engine::<f32>(1e-4);
    assert!(worst <= 1e-3, "{worst:e}");
}

#[test]
fn the_bile_variant_conserves_ged_ext_ged_and_ged_bi_in_one_law() {
    // Without the pass-through into the intestinal lumen the excreted gadoxetate stays in the
    // bile: ged_ext, ged and ged_bi are one law, of coefficients 1, and ged_bi lives in the
    // voxel's bile, the third point parameter.
    let (spec, dir) = bile_cells();
    let model = CellModel::load(&spec, &fields(), &dir).unwrap();
    let ids = &model.source.state_ids;
    let state = |id: &str| ids.iter().position(|s| s == id).unwrap();
    let mut sorted = ids.clone();
    sorted.sort();
    assert_eq!(sorted, ["ged", "ged_bi", "ged_ext", "tsim"]);
    assert_eq!(model.links[0].state, state("ged_ext"));
    let mut law = vec![
        (state("ged_ext"), 1.0),
        (state("ged"), 1.0),
        (state("ged_bi"), 1.0),
    ];
    law.sort_by_key(|&(k, _)| k);
    assert_eq!(
        model.laws,
        [CellLaw {
            states: law,
            closing: Some(0),
        }]
    );
    assert_eq!(model.compartment[state("ged_bi")], CellCompartment::Bile);
    assert!(model.bile);
    assert!(model.fixed.is_empty());
    assert_eq!(
        model.source.parameter_ids,
        ["Vext", "Vli", "Vbi", "f_metabolism"]
    );
}

#[test]
fn compartments_are_shares_of_the_voxel_and_their_litres_are_physical() {
    // A voxel of 100 um (1e6 um^3, 1e-9 L) of tissue 0.8, blood 0.15 and bile 0.005: the model's
    // compartments are its phases in units of the voxel's volume, which in litres are those of
    // the voxel, `phi t V`, `(1 - phi - beta) t V` and `beta t V`.
    let (h, t) = (100.0f64, 0.8);
    let volume = h.powi(3);
    let shares = PhaseShares {
        blood: 0.15,
        bile: 0.005,
    };
    let (spec, dir) = bile_cells();
    let model = CellModel::load(&spec, &fields(), &dir).unwrap();
    let state = |id: &str| model.source.state_ids.iter().position(|s| s == id).unwrap();
    let close = |ours: f64, theirs: f64, what: &str| {
        assert!(
            (ours - theirs).abs() <= 1e-15 * theirs.abs(),
            "{what}: {ours:e}, not {theirs:e}"
        );
    };
    let cells_share = 1.0 - 0.15 - 0.005;
    for (id, share, litres) in [
        ("ged_ext", 0.15 * t, 1.2e-10),
        ("ged", cells_share * t, 0.8 * 0.845 * 1e-9),
        ("ged_bi", 0.005 * t, 0.8 * 0.005 * 1e-9),
    ] {
        let size = voxel::cells::size(&model, shares, state(id), t, volume);
        close(size, share, id);
        close(physical(size, volume), litres, &format!("{id} in litres"));
    }
    // The point parameters are those sizes, then the study's parameter.
    let point: Vec<f64> = model.point(shares, t, volume, &[]).collect();
    assert_eq!(point, [0.15 * t, cells_share * t, 0.005 * t, 1.0]);
    // The absolute tolerance, a concentration, scaled by the lesser share of the blood and the
    // hepatocytes (the blood's), not by the bile's.
    assert_eq!(model.integration_atol(shares), 1e-9 * 0.15);
    assert_eq!(shares.least(), 0.15);
    let thin_blood = PhaseShares {
        blood: 0.9,
        bile: 0.005,
    };
    assert_eq!(thin_blood.least(), 1.0 - 0.9 - 0.005);
    // A compartment of a fixed size is its litres in every voxel: the plain model's bile of 1 L
    // and lumen of 0.1 L, in units of a voxel of 100 um and of 20 um.
    let (plain, _) = gadoxetate();
    let plain_state = |id: &str| plain.source.state_ids.iter().position(|s| s == id).unwrap();
    for h in [100.0f64, 20.0] {
        let volume = h.powi(3);
        for (id, litres) in [("ged_bi", 1.0), ("ged_lumen", 0.1)] {
            let size = voxel::cells::size(&plain, SHARES, plain_state(id), t, volume);
            close(size, litres / (volume * LITRES_PER_UM3), id);
            close(physical(size, volume), litres, &format!("{id} in litres"));
        }
    }
    // An amount in mM um^3 of the engine in mmol.
    close(physical(2.0e9, 1.0), 2.0e-6, "2e9 mM um^3");
}

#[test]
fn a_rate_not_homogeneous_in_the_volumes_is_refused_naming_it() {
    // A reaction whose rate is a concentration per time, `k S`, not an amount per time: in
    // units of the voxel's volume it would give another concentration than in litres.
    let sbml = inline_model(
        &UNIT,
        &[("S", "Vb", 1.0), ("P", "Vc", 1.0)],
        &[(&["S"], &["P"])],
        "",
    )
    .replace("<ci>k</ci><ci>Vb</ci><ci>S</ci>", "<ci>k</ci><ci>S</ci>");
    let message = refusal(load_inline("concentration_rate", &sbml, Vec::new()));
    assert!(
        message.contains("the rate of the reaction 'r0' is")
            && message.contains("homogeneous of degree 1"),
        "{message}"
    );
    // A rate rule of a state which is no species, reading a volume: it must stay as the volumes
    // and amounts double.
    let rule = format!(
        r#"<listOfRules><rateRule variable="k"><math {MATH}><apply><divide/><cn>1</cn><ci>Vb</ci></apply></math></rateRule></listOfRules>"#
    );
    let sbml = inline_model(
        &UNIT,
        &[("S", "Vb", 1.0), ("P", "Vc", 1.0)],
        &[(&["S"], &["P"])],
        &rule,
    );
    let message = refusal(load_inline("volume_rule", &sbml, Vec::new()));
    assert!(
        message.contains("the rate of the rate rule of 'k' is")
            && message.contains("homogeneous of degree 1"),
        "{message}"
    );
}

/// The kinetic law of [`inline_model`]'s first reaction, `k Vb S`, in MathML.
const LAW: &str = "<apply><times/><ci>k</ci><ci>Vb</ci><ci>S</ci></apply>";

/// The model of [`inline_model`] of `S` (blood) -> `P` (cells) with the kinetic law `law` in
/// place of `k Vb S` and the constant parameter `g = 0` beside `k`.
fn inline_law(law: &str) -> String {
    inline_model(
        &UNIT,
        &[("S", "Vb", 1.0), ("P", "Vc", 1.0)],
        &[(&["S"], &["P"])],
        "",
    )
    .replace(LAW, law)
    .replace(
        r#"<parameter id="k" value="1" constant="false"/>"#,
        r#"<parameter id="k" value="1" constant="false"/><parameter id="g" value="0" constant="true"/>"#,
    )
}

#[test]
fn a_rate_with_a_threshold_in_the_volumes_is_refused_naming_it() {
    // `k Vb S` while the amount `Vb S` is above 1e-6, else 0: in units of the voxel's volume
    // (amounts of about 0.1) the first piece holds, in litres (about 1e-10 mmol in a voxel of
    // 100 um) the other. Close to the voxel's phases both points of a factor 2 hold the first.
    let amount = "<apply><times/><ci>Vb</ci><ci>S</ci></apply>";
    let threshold = format!(
        "<piecewise><piece>{LAW}<apply><gt/>{amount}<cn>1e-6</cn></apply></piece>\
         <otherwise><cn>0</cn></otherwise></piecewise>"
    );
    // `k Vb S` but at least 1e-12, an amount per time, at any scale.
    let floor = format!("<apply><max/>{LAW}<cn>1e-12</cn></apply>");
    for (name, law, cause) in [
        (
            "threshold",
            threshold,
            "it compares terms of the degrees 1 and 0",
        ),
        ("floor", floor, "it bounds terms of the degrees 1 and 0"),
    ] {
        let message = refusal(load_inline(name, &inline_law(&law), Vec::new()));
        assert!(
            message.contains("the rate of the reaction 'r0' is of no one degree")
                && message.contains(cause)
                && message.contains("homogeneous of degree 1"),
            "{name}: {message}"
        );
    }
}

#[test]
fn a_rate_of_0_by_a_study_parameter_is_checked_for_its_degree_and_one_by_a_constant_0_is_0() {
    // `g S` with `g = 0` set by the study: 0 at every point, a concentration per time in its
    // form, and any other value of the study's `g` gives a rate of another degree. A check of
    // values at points takes it as homogeneous; it is refused.
    let law = inline_law("<apply><times/><ci>g</ci><ci>S</ci></apply>");
    let message = refusal(load_inline(
        "zero_rate",
        &law,
        vec![study_parameter("g", 0.0)],
    ));
    assert!(
        message.contains("the rate of the reaction 'r0' is of degree 0, not 1")
            && message.contains("homogeneous of degree 1"),
        "{message}"
    );
    // The model's own constant `g = 0`, which no study, rule or start sets: the switch of a
    // reaction the model holds off (the SPT model's `f_tpm` of its exchange with the body), 0
    // at every scale. It loads; so does a reaction of a constant above 0 of a degree 1 rate.
    load_inline("constant_zero_rate", &law, Vec::new()).unwrap();
    let one = law.replace(
        r#"<parameter id="g" value="0" constant="true"/>"#,
        r#"<parameter id="g" value="2" constant="true"/>"#,
    );
    let message = refusal(load_inline("constant_rate", &one, Vec::new()));
    assert!(
        message.contains("the rate of the reaction 'r0' is of degree 0, not 1"),
        "{message}"
    );
}

#[test]
fn rates_homogeneous_through_pieces_and_bounds_are_loaded() {
    // Pieces of the same degree on conditions of concentrations, a maximum of two amounts per
    // time, a comparison of an amount with 0 and a concentration's Michaelis-Menten term: each
    // homogeneous of degree 1 in the compartments' sizes and the amounts at every scale.
    let twice = "<apply><times/><cn>2</cn><ci>k</ci><ci>Vb</ci><ci>S</ci></apply>";
    let other = "<apply><times/><ci>k</ci><ci>Vc</ci><ci>P</ci></apply>";
    let amount = "<apply><times/><ci>Vb</ci><ci>S</ci></apply>";
    let saturating = "<apply><divide/><apply><times/><ci>Vb</ci><ci>S</ci></apply>\
                      <apply><plus/><cn>0.5</cn><ci>S</ci></apply></apply>";
    for (name, law) in [
        (
            "pieces",
            format!(
                "<piecewise><piece>{LAW}<apply><lt/><ci>S</ci><cn>0.5</cn></apply></piece>\
                 <otherwise>{twice}</otherwise></piecewise>"
            ),
        ),
        ("bound", format!("<apply><max/>{LAW}{other}</apply>")),
        (
            "positive",
            format!(
                "<piecewise><piece>{LAW}<apply><gt/>{amount}<cn>0</cn></apply></piece>\
                 <otherwise><cn>0</cn></otherwise></piecewise>"
            ),
        ),
        ("saturating", saturating.to_string()),
    ] {
        let loaded = load_inline(name, &inline_law(&law), Vec::new());
        assert!(loaded.is_ok(), "{name}: {:?}", loaded.err());
    }
}

/// The namespace declaration of MathML.
const MATH: &str = r#"xmlns="http://www.w3.org/1998/Math/MathML""#;

/// A model of the compartments `compartments` (each `id` of its size), with the species
/// `species` (each `id` in its compartment `c` at its initial concentration), the parameter
/// `k = 1` (not constant), the reactions `reactions` (each a `(reactants, products)` of mass
/// action at the rate `k` times the amount of its first reactant, `k V S` of its concentration
/// `S` in its compartment `V`) and the SBML `rest` after the reactions.
fn inline_model(
    compartments: &[(&str, f64)],
    species: &[(&str, &str, f64)],
    reactions: &[(&[&str], &[&str])],
    rest: &str,
) -> String {
    let compartment_of = |id: &str| {
        (species.iter())
            .find(|(s, _, _)| *s == id)
            .map(|&(_, c, _)| c)
            .unwrap()
    };
    let compartments: String = compartments
        .iter()
        .map(|(id, size)| format!(r#"<compartment id="{id}" size="{size}" constant="true"/>"#))
        .collect();
    let species: String = species
        .iter()
        .map(|(id, c, concentration)| {
            format!(
                r#"<species id="{id}" compartment="{c}" initialConcentration="{concentration}" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>"#
            )
        })
        .collect();
    let references = |ids: &[&str]| -> String {
        ids.iter()
            .map(|id| {
                format!(r#"<speciesReference species="{id}" stoichiometry="1" constant="true"/>"#)
            })
            .collect()
    };
    let reactions: String = reactions
        .iter()
        .enumerate()
        .map(|(i, (reactants, products))| {
            let products = match products.is_empty() {
                true => String::new(),
                false => format!("<listOfProducts>{}</listOfProducts>", references(products)),
            };
            format!(
                r#"<reaction id="r{i}" reversible="false"><listOfReactants>{}</listOfReactants>{products}<kineticLaw><math {MATH}><apply><times/><ci>k</ci><ci>{}</ci><ci>{}</ci></apply></math></kineticLaw></reaction>"#,
                references(reactants),
                compartment_of(reactants[0]),
                reactants[0]
            )
        })
        .collect();
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="inline"><listOfCompartments>{compartments}</listOfCompartments><listOfSpecies>{species}</listOfSpecies><listOfParameters><parameter id="k" value="1" constant="false"/></listOfParameters><listOfReactions>{reactions}</listOfReactions>{rest}</model></sbml>"#
    )
}

/// The compartments `Vb` and `Vc` of size 1.
const UNIT: [(&str, f64); 2] = [("Vb", 1.0), ("Vc", 1.0)];

/// The cell model of `sbml`, written into a scratch directory of the test `name`, for a study
/// coupling its species `S` (in `Vb`) to the field `ged`, its volumes `Vb` and `Vc`, its
/// parameters `parameters`.
fn load_inline(
    name: &str,
    sbml: &str,
    parameters: Vec<CellParameter>,
) -> Result<CellModel, VoxelError> {
    let dir = common::studies::scratch("cells_model", name);
    std::fs::write(dir.join("model.xml"), sbml).unwrap();
    let (study, _) = study_cells();
    let spec = CellsSpec {
        model: PathBuf::from("model.xml"),
        species: vec![SpeciesLink {
            species: "S".into(),
            field: "ged".into(),
        }],
        volumes: VolumeLink {
            blood: "Vb".into(),
            cells: "Vc".into(),
            bile: None,
        },
        parameters,
        outputs: Vec::new(),
        ..study
    };
    CellModel::load(&spec, &fields(), &dir)
}

/// The message of the refusal `result`, a [`VoxelError::Cells`].
fn refusal(result: Result<CellModel, VoxelError>) -> String {
    let error = result.unwrap_err();
    let message = error.to_string();
    eprintln!("{message}");
    assert!(
        matches!(&error, VoxelError::Cells(m) if message == format!("the cell model: {m}")),
        "{error:?}"
    );
    message
}

/// S (blood, 1 mM) -> P (cells, 2 mM) -> Q (`Vf`, 4 mM), the blood of size 5, the cells of 3
/// and `Vf` of 7.
fn chain() -> String {
    inline_model(
        &[("Vb", 5.0), ("Vc", 3.0), ("Vf", 7.0)],
        &[("S", "Vb", 1.0), ("P", "Vc", 2.0), ("Q", "Vf", 4.0)],
        &[(&["S"], &["P"]), (&["P"], &["Q"])],
        "",
    )
}

#[test]
fn a_species_starts_at_its_initial_concentration_in_each_compartment() {
    let model = load_inline("chain", &chain(), Vec::new()).unwrap();
    let ids = &model.source.state_ids;
    let state = |id: &str| ids.iter().position(|s| s == id).unwrap();
    assert_eq!(model.compartment[state("S")], CellCompartment::Blood);
    assert_eq!(model.compartment[state("P")], CellCompartment::Cells);
    assert_eq!(model.compartment[state("Q")], CellCompartment::Fixed(7.0));
    // The amounts at the defaults are 5, 6 and 28: each over its own compartment's size.
    assert_eq!(model.initial[state("S")], CellInitial::Concentration(1.0));
    assert_eq!(model.initial[state("P")], CellInitial::Concentration(2.0));
    assert_eq!(model.initial[state("Q")], CellInitial::Concentration(4.0));
}

#[test]
fn a_parameter_setting_the_size_of_a_fixed_compartment_is_refused() {
    let vf = CellParameter {
        id: "Vf".into(),
        value: Coefficient::Constant(7.0),
        replace: None,
    };
    let message = refusal(load_inline("fixed_parameter", &chain(), vec![vf]));
    assert!(
        message.contains("the parameter 'Vf' sets the size of the compartment of the species 'Q'"),
        "{message}"
    );
}

#[test]
fn a_model_with_an_event_is_refused_naming_events() {
    let event = format!(
        r#"<listOfEvents><event id="e" useValuesFromTriggerTime="true"><trigger initialValue="false" persistent="true"><math {MATH}><apply><gt/><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">t</csymbol><cn>1</cn></apply></math></trigger><listOfEventAssignments><eventAssignment variable="k"><math {MATH}><cn>2</cn></math></eventAssignment></listOfEventAssignments></event></listOfEvents>"#
    );
    let sbml = inline_model(
        &UNIT,
        &[("S", "Vb", 1.0), ("P", "Vc", 1.0)],
        &[(&["S"], &["P"])],
        &event,
    );
    let message = refusal(load_inline("event", &sbml, Vec::new()));
    assert!(message.contains("events"), "{message}");
}

#[test]
fn a_model_reading_the_time_is_refused() {
    // The rate constant k grows with the time: each split step of a voxel starts at the model's
    // time 0, so the rate would restart with it.
    let rule = format!(
        r#"<listOfRules><rateRule variable="k"><math {MATH}><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">t</csymbol></math></rateRule></listOfRules>"#
    );
    let sbml = inline_model(
        &UNIT,
        &[("S", "Vb", 1.0), ("P", "Vc", 1.0)],
        &[(&["S"], &["P"])],
        &rule,
    );
    let message = refusal(load_inline("time", &sbml, Vec::new()));
    assert!(
        message.contains(
            "the model reads the time: the voxel engine integrates each split step from the time \
             0 of the model"
        ),
        "{message}"
    );
}

#[test]
fn a_linked_species_in_no_law_takes_its_integrated_amount() {
    // S decays: no law holds it. Its field takes what the model leaves in it, like a link that
    // closes no law; it closes none, and the cells sum no amount of a field.
    let sbml = inline_model(&UNIT, &[("S", "Vb", 1.0)], &[(&["S"], &[])], "");
    let model = load_inline("decay", &sbml, Vec::new()).unwrap();
    assert_eq!(model.links.len(), 1);
    assert_eq!(model.links[0].law, None);
    assert!(
        model.laws.iter().all(|l| l.closing.is_none()),
        "{:?}",
        model.laws
    );
    assert!(!model.closes(0));
    assert_eq!(model.link_weight(0), 0.0);
    assert_eq!(model.amount_count(), 0);
}

#[test]
fn the_spt_model_couples_s_ext_and_p_ext_in_one_law_closed_by_s_ext() {
    // The SPT model of the lobule studies: S_ext (the plasma's substrate) linked to the field S
    // and P_ext (the plasma's product) to P, both of the blood phase. The import of S, its
    // conversion to P (and T, which the cells detoxify) and the export of P conserve S_ext + S +
    // P + P_ext: one law holds both links' states, closed by S_ext, the first link of the
    // blood; P_ext counts in S's units at its coefficient over S_ext's, 1.
    let (spec, dir) = spt_cells();
    let model = CellModel::load(&spec, &spt_fields(5.0, 0.0), &dir).unwrap();
    let ids = &model.source.state_ids;
    let state = |id: &str| ids.iter().position(|s| s == id).unwrap();
    let fields: Vec<(&str, &str, Phase)> = (model.links.iter())
        .map(|l| (ids[l.state].as_str(), l.field.as_str(), l.phase))
        .collect();
    assert_eq!(
        fields,
        [("S_ext", "S", Phase::Blood), ("P_ext", "P", Phase::Blood)]
    );
    let j = model.links[0].law.expect("S_ext is in a law");
    assert_eq!(model.links[1].law, Some(j));
    let law = &model.laws[j];
    let mut states: Vec<&str> = law.states.iter().map(|&(k, _)| ids[k].as_str()).collect();
    states.sort();
    assert_eq!(states, ["P", "P_ext", "S", "S_ext"]);
    assert!(
        law.states.iter().all(|&(_, w)| w == 1.0),
        "{:?}",
        law.states
    );
    assert_eq!(law.closing, Some(0));
    assert!(model.closes(0) && !model.closes(1));
    assert_eq!(model.link_weight(0), 1.0);
    assert_eq!(model.link_weight(1), 1.0);
    let phase: Vec<usize> = model.phase_links(Phase::Blood).map(|(l, _)| l).collect();
    assert_eq!(phase, [0, 1]);
    assert_eq!(model.phase_links(Phase::Bile).count(), 0);
    // The cells store every state but the links; they sum each stored species and S's amount
    // in the cells.
    assert!(!model.is_linked(state("S")) && model.is_linked(state("P_ext")));
    let species = (model.stored.iter()).filter(|&&k| model.species[k]).count();
    assert_eq!(model.amount_count(), species + 1);
}

#[test]
fn overlapping_laws_are_refused() {
    // S -> B + C conserves S + B and S + C, which share S.
    let sbml = inline_model(
        &UNIT,
        &[("S", "Vb", 1.0), ("B", "Vc", 1.0), ("C", "Vc", 1.0)],
        &[(&["S"], &["B", "C"])],
        "",
    );
    let message = refusal(load_inline("overlap", &sbml, Vec::new()));
    assert!(
        message.contains("the state 'S' is in two conservation laws of the model")
            && message
                .contains("the voxel engine projects onto disjoint laws with coefficients >= 0"),
        "{message}"
    );
}

#[test]
fn a_law_with_a_negative_coefficient_is_refused() {
    // C -> S + B at the rate k C and D + C -> D at the rate k D (D a catalyst, constant) conserve
    // S - B and D: no laws of coefficients >= 0 span them, so the basis is the reduced row
    // echelon form, with a negative coefficient. (Two rates of the same expression would be one
    // term and conserve 2 S + C and 2 B + C.)
    let sbml = inline_model(
        &UNIT,
        &[
            ("S", "Vb", 1.0),
            ("B", "Vc", 1.0),
            ("C", "Vc", 1.0),
            ("D", "Vc", 1.0),
        ],
        &[(&["C"], &["S", "B"]), (&["D", "C"], &["D"])],
        "",
    );
    let message = refusal(load_inline("negative", &sbml, Vec::new()));
    assert!(
        message.contains(
            "the conservation law S - B of the model has the negative coefficient -1 of 'B'"
        ) && message
            .contains("the voxel engine projects onto disjoint laws with coefficients >= 0"),
        "{message}"
    );
}

#[test]
fn a_coupled_species_outside_the_blood_is_refused() {
    // S in the cells, or in a compartment of a fixed size: the voxel engine exchanges the
    // coupled species with the voxel's blood, so it must sit in cells.volumes.blood.
    for (name, place) in [("in_cells", "Vc"), ("in_fixed", "Vf")] {
        let sbml = inline_model(
            &[("Vb", 1.0), ("Vc", 1.0), ("Vf", 2.0)],
            &[("S", place, 1.0), ("P", "Vb", 1.0)],
            &[(&["S"], &["P"])],
            "",
        );
        let message = refusal(load_inline(name, &sbml, Vec::new()));
        assert!(
            message.contains(&format!(
                "cells.species 'S' is in the compartment '{place}', not in the blood \
                 compartment 'Vb' (cells.volumes.blood)"
            )),
            "{message}"
        );
    }
}

#[test]
fn the_load_refuses_a_spec_check_voxel_cells_refuses_in_its_words() {
    // CellModel::load takes a spec no check has seen: it keeps the guards of
    // `contracts::check_voxel_cells` on the species and the parameters, in its words.
    let dir = common::studies::scratch("cells_model", "unchecked_spec");
    std::fs::write(dir.join("model.xml"), chain()).unwrap();
    let (study, _) = study_cells();
    let spec = CellsSpec {
        model: PathBuf::from("model.xml"),
        species: vec![
            SpeciesLink {
                species: "S".into(),
                field: "ged".into(),
            };
            2
        ],
        volumes: VolumeLink {
            blood: "Vb".into(),
            cells: "Vc".into(),
            bile: None,
        },
        parameters: Vec::new(),
        outputs: Vec::new(),
        ..study
    };
    let message = refusal(CellModel::load(&spec, &fields(), &dir));
    assert!(
        message.contains(
            "cells.species[1]: field 'ged' is linked to 'S' already (cells.species[0]): a field \
             holds one species of the model"
        ),
        "{message}"
    );
    // A species linked twice, a field the study does not have, no link to the blood, a link to
    // the bile without its compartment.
    let link = |species: &str, field: &str| SpeciesLink {
        species: species.into(),
        field: field.into(),
    };
    for (species, expected) in [
        (
            vec![link("S", "ged"), link("S", "ged_bile")],
            "cells.species[1]: species 'S' is linked already (cells.species[0])",
        ),
        (
            vec![link("S", "other")],
            "cells.species[0].field 'other': the study has no field 'other', its fields are \
             [ged, ged_bile]",
        ),
        (
            vec![link("S", "ged_bile")],
            "cells.species: the cells need a species linked to a field of the blood phase",
        ),
        (
            vec![link("S", "ged"), link("Q", "ged_bile")],
            "cells.species[1] 'Q': the species of the bile field 'ged_bile' lives in \
             cells.volumes.bile, which the study does not give",
        ),
    ] {
        let linked = CellsSpec {
            species,
            ..spec.clone()
        };
        let message = refusal(CellModel::load(&linked, &fields(), &dir));
        assert!(message.contains(expected), "{message}");
    }
    // Two fields of the blood phase of different porosities.
    let mut porous = spt_fields(0.0, 0.0);
    porous[1].porosity = Coefficient::Constant(0.2);
    let (spt, spt_dir) = spt_cells();
    let message = refusal(CellModel::load(&spt, &porous, &spt_dir));
    assert!(
        message.contains(
            "cells.species: the cells' blood compartment is one share of the tissue, and the \
             fields of the blood phase they link give two: 'S' porosity 0.15, 'P' porosity 0.2"
        ),
        "{message}"
    );
    // Tables over two maps: the cells take the values of one map per voxel.
    let table = CellParameter {
        id: "k".into(),
        value: Coefficient::Table(contracts::Table {
            map: "zonation".into(),
            points: vec![[0.0, 1.0], [1.0, 2.0]],
        }),
        replace: Some(contracts::Replace {
            map: "m".into(),
            above: 0.5,
            value: Coefficient::Constant(2.0),
        }),
    };
    let one = CellsSpec {
        species: spec.species[..1].to_vec(),
        parameters: vec![table],
        ..spec
    };
    let message = refusal(CellModel::load(&one, &fields(), &dir));
    assert!(
        message.contains(
            "cells.parameters[0] 'k': map 'm': the voxel engine takes the cell parameters' \
             tables over one map, the lobules' zonation, and they name 'zonation' as well"
        ),
        "{message}"
    );
}

#[test]
fn the_gadoxetate_variant_couples_ged_ext_and_ged_bi() {
    // The variant of the bile phase linked to both fields: ged_ext to the blood's field ged,
    // ged_bi (in the voxel's bile Vbi) to the bile's field ged_bile, the links in the order the
    // study lists them; both in the one law of ged_ext, ged and ged_bi, which the blood's link
    // closes in whichever order; the cells store ged and tsim alone; the bile's field counts in
    // the blood's at the ratio of their coefficients, 1.
    let (spec, dir) = two_links();
    let mut reversed = spec.clone();
    reversed.species.reverse();
    for (spec, [blood, bile]) in [(spec, [0, 1]), (reversed, [1, 0])] {
        let model = CellModel::load(&spec, &fields(), &dir).unwrap();
        let ids = &model.source.state_ids;
        let state = |id: &str| ids.iter().position(|s| s == id).unwrap();
        let links = [
            CellLink {
                state: state("ged_ext"),
                field: "ged".into(),
                phase: Phase::Blood,
                law: Some(0),
            },
            CellLink {
                state: state("ged_bi"),
                field: "ged_bile".into(),
                phase: Phase::Bile,
                law: Some(0),
            },
        ];
        assert_eq!(model.links[blood], links[0]);
        assert_eq!(model.links[bile], links[1]);
        let mut law = vec![
            (state("ged_ext"), 1.0),
            (state("ged"), 1.0),
            (state("ged_bi"), 1.0),
        ];
        law.sort_by_key(|&(k, _)| k);
        assert_eq!(
            model.laws,
            [CellLaw {
                states: law,
                closing: Some(blood),
            }]
        );
        assert!(model.closes(blood) && !model.closes(bile));
        let stored: Vec<&str> = model.stored.iter().map(|&k| ids[k].as_str()).collect();
        let mut sorted = stored.clone();
        sorted.sort();
        assert_eq!(sorted, ["ged", "tsim"]);
        assert!(model.is_linked(state("ged_bi")) && !model.is_linked(state("ged")));
        assert_eq!(model.link_weight(bile), 1.0);
        assert_eq!(model.link_weight(blood), 1.0);
        // The amounts the cells sum: ged, then the blood's field's amount in the cells.
        assert_eq!(model.amount_count(), 2);
    }
    // One link alone, of the blood.
    let (spec, dir) = bile_cells();
    let model = CellModel::load(&spec, &fields(), &dir).unwrap();
    assert_eq!(model.links.len(), 1);
    assert_eq!(model.phase_links(Phase::Bile).count(), 0);
    assert!(model.closes(0));
}

/// The cell model of `sbml`, written into a scratch directory of the test `name`, for a study
/// linking its species `S` (in `Vb`) to the blood's field `ged` and `B` (in `Vbi`) to the bile's
/// field `ged_bile`, its volumes `Vb`, `Vc` and `Vbi`.
fn load_two_links(name: &str, sbml: &str) -> Result<CellModel, VoxelError> {
    let dir = common::studies::scratch("cells_model", name);
    std::fs::write(dir.join("model.xml"), sbml).unwrap();
    let (study, _) = study_cells();
    let link = |species: &str, field: &str| SpeciesLink {
        species: species.into(),
        field: field.into(),
    };
    let spec = CellsSpec {
        model: PathBuf::from("model.xml"),
        species: vec![link("S", "ged"), link("B", "ged_bile")],
        volumes: VolumeLink {
            blood: "Vb".into(),
            cells: "Vc".into(),
            bile: Some("Vbi".into()),
        },
        parameters: Vec::new(),
        outputs: Vec::new(),
        ..study
    };
    CellModel::load(&spec, &fields(), &dir)
}

#[test]
fn links_in_different_laws_each_close_their_own() {
    // S -> P with B untouched conserves S + P and B apart: S closes the one, B (of the bile, the
    // first link of its law) the other. B degraded is in no law: its field takes what the model
    // leaves in it. S -> P -> B is one law, closed by S; and a bile species outside the bile's
    // compartment is refused.
    let compartments = [("Vb", 1.0), ("Vc", 1.0), ("Vbi", 1.0)];
    let species = [("S", "Vb", 1.0), ("P", "Vc", 1.0), ("B", "Vbi", 1.0)];
    let apart = inline_model(&compartments, &species, &[(&["S"], &["P"])], "");
    let model = load_two_links("apart", &apart).unwrap();
    let (s_law, b_law) = (model.links[0].law.unwrap(), model.links[1].law.unwrap());
    assert_ne!(s_law, b_law);
    assert_eq!(model.laws[s_law].closing, Some(0));
    assert_eq!(model.laws[b_law].closing, Some(1));
    assert!(model.closes(0) && model.closes(1));
    assert_eq!((model.link_weight(0), model.link_weight(1)), (1.0, 1.0));
    // Two closing links: the cells sum P and the amounts of both fields in the cells.
    assert_eq!(model.amount_count(), 3);
    // B degraded, in no law at all.
    let lost = inline_model(
        &compartments,
        &species,
        &[(&["S"], &["P"]), (&["B"], &[])],
        "",
    );
    let model = load_two_links("bile_in_no_law", &lost).unwrap();
    assert_eq!(model.links[1].law, None);
    assert!(model.closes(0) && !model.closes(1));
    assert_eq!(model.link_weight(1), 0.0);
    let one = inline_model(
        &compartments,
        &species,
        &[(&["S"], &["P"]), (&["P"], &["B"])],
        "",
    );
    let model = load_two_links("one_law", &one).unwrap();
    assert_eq!(model.links.len(), 2);
    assert_eq!(model.laws.len(), 1);
    assert_eq!(model.laws[0].states.len(), 3);
    assert_eq!(model.laws[0].closing, Some(0));
    let outside = [("S", "Vb", 1.0), ("P", "Vc", 1.0), ("B", "Vc", 1.0)];
    let sbml = inline_model(
        &compartments,
        &outside,
        &[(&["S"], &["P"]), (&["P"], &["B"])],
        "",
    );
    let message = refusal(load_two_links("bile_outside", &sbml));
    assert!(
        message.contains(
            "cells.species 'B' is in the compartment 'Vc', not in the bile compartment 'Vbi' \
             (cells.volumes.bile)"
        ),
        "{message}"
    );
}

/// The model S (blood) -> P (cells) of [`UNIT`] with the parameter `y` of the rate rule 0 and
/// the SBML `rest` after the reactions (initial assignments).
fn with_starts(rest: &str) -> String {
    inline_model(
        &UNIT,
        &[("S", "Vb", 1.0), ("P", "Vc", 0.0)],
        &[(&["S"], &["P"])],
        rest,
    )
    .replace(
        r#"<parameter id="k" value="1" constant="false"/>"#,
        r#"<parameter id="k" value="1" constant="false"/><parameter id="y" value="0" constant="false"/><parameter id="c" value="0.25" constant="true"/>"#,
    )
    .replace(
        "</listOfReactions>",
        &format!(
            r#"</listOfReactions><listOfRules><rateRule variable="y"><math {MATH}><cn>0</cn></math></rateRule></listOfRules>"#
        ),
    )
}

/// The initial assignments of `assignments` (each a symbol and its MathML) as SBML.
fn initial_assignments(assignments: &[(&str, &str)]) -> String {
    let each: String = (assignments.iter())
        .map(|(symbol, math)| {
            format!(r#"<initialAssignment symbol="{symbol}"><math {MATH}>{math}</math></initialAssignment>"#)
        })
        .collect();
    format!("<listOfInitialAssignments>{each}</listOfInitialAssignments>")
}

/// A model's starts: its name, its initial assignments (each a symbol and its MathML) and the
/// study's parameters.
type Start<'a> = (&'a str, Vec<(&'a str, String)>, Vec<CellParameter>);

#[test]
fn a_start_which_reads_a_volume_or_an_amount_is_refused() {
    // The engine starts each voxel from the model's start at its default sizes, a species at
    // that concentration: a start which reads the compartments' sizes (in units of the voxel's
    // volume in a run, the litres at the defaults) or the amounts would start the voxel
    // elsewhere than the model at the voxel's sizes. Refused: an amount set from another
    // compartment's size, a state which is no species set from a size or from an amount, a
    // compartment the engine sizes set from another, each through a parameter as well.
    let times = |a: &str, b: &str| format!("<apply><times/>{a}{b}</apply>");
    let ci = |id: &str| format!("<ci>{id}</ci>");
    let cn = |x: f64| format!("<cn>{x}</cn>");
    for (name, assignments, read) in [
        // P's concentration 2 Vb: its amount 2 Vb Vc.
        (
            "amount_from_volume",
            vec![("P", times(&cn(2.0), &ci("Vb")))],
            ("P", "Vb"),
        ),
        ("state_from_volume", vec![("y", ci("Vc"))], ("y", "Vc")),
        ("state_from_amount", vec![("y", ci("S"))], ("y", "S")),
        (
            "volume_from_volume",
            vec![("Vc", times(&cn(2.0), &ci("Vb")))],
            ("Vc", "Vb"),
        ),
        (
            "through_a_parameter",
            vec![("c", ci("Vb")), ("P", ci("c"))],
            ("c", "Vb"),
        ),
    ] {
        let assignments: Vec<(&str, &str)> =
            assignments.iter().map(|(s, m)| (*s, m.as_str())).collect();
        let sbml = with_starts(&initial_assignments(&assignments));
        let message = refusal(load_inline(name, &sbml, Vec::new()));
        let (start, reads) = read;
        assert!(
            message.contains(&format!(
                "the start of '{start}' reads '{reads}', a compartment's size or an amount: the \
                 voxel engine starts each voxel from the model's start at its default sizes"
            )),
            "{name}: {message}"
        );
    }
    // Accepted: a concentration from numbers and parameters (P at 0.5 and at c), a state from
    // a parameter, and a parameter of the study, which takes the study's value whatever its
    // start.
    let cases: [Start<'_>; 3] = [
        (
            "concentration",
            vec![("P", times(&cn(2.0), &ci("c")))],
            Vec::new(),
        ),
        ("state_from_parameter", vec![("y", ci("c"))], Vec::new()),
        (
            "study_parameter",
            vec![("c", ci("Vb"))],
            vec![CellParameter {
                id: "c".into(),
                value: Coefficient::Constant(0.25),
                replace: None,
            }],
        ),
    ];
    for (name, assignments, parameters) in cases {
        let assignments: Vec<(&str, &str)> =
            assignments.iter().map(|(s, m)| (*s, m.as_str())).collect();
        let sbml = with_starts(&initial_assignments(&assignments));
        let model = load_inline(name, &sbml, parameters).unwrap();
        let state = |id: &str| model.source.state_ids.iter().position(|s| s == id).unwrap();
        if name == "concentration" {
            assert_eq!(model.initial[state("P")], CellInitial::Concentration(0.5));
        }
        if name == "state_from_parameter" {
            assert_eq!(model.initial[state("y")], CellInitial::Value(0.25));
        }
    }
}

#[test]
fn a_start_reading_a_study_parameter_starts_at_the_study_value() {
    // P's initial concentration and y's start are the parameter c (0.25 in the model): with c
    // set to 0.5 by the study, the voxels start where the study's model starts, at 0.5, not at
    // the model's default; c's own start in the model (from Vb) gives way to the study's value.
    let ci = |id: &str| format!("<ci>{id}</ci>");
    let starts = [("P", ci("c")), ("y", ci("c")), ("c", ci("Vb"))];
    let assignments: Vec<(&str, &str)> = starts.iter().map(|(s, m)| (*s, m.as_str())).collect();
    let sbml = with_starts(&initial_assignments(&assignments));
    let c = |value: f64| CellParameter {
        id: "c".into(),
        value: Coefficient::Constant(value),
        replace: None,
    };
    for (value, name) in [(0.5, "study_start_half"), (0.25, "study_start_quarter")] {
        let model = load_inline(name, &sbml, vec![c(value)]).unwrap();
        let state = |id: &str| model.source.state_ids.iter().position(|s| s == id).unwrap();
        assert_eq!(model.initial[state("P")], CellInitial::Concentration(value));
        assert_eq!(model.initial[state("y")], CellInitial::Value(value));
    }
}

/// The study's parameter `id` as the table [[0, 1], [1, 2]] over the zonation.
fn zonated_parameter(id: &str) -> CellParameter {
    CellParameter {
        id: id.into(),
        value: Coefficient::Table(contracts::Table {
            map: "zonation".into(),
            points: vec![[0.0, 1.0], [1.0, 2.0]],
        }),
        replace: None,
    }
}

#[test]
fn a_start_which_reads_a_zonated_parameter_is_refused() {
    // The parameter c is a table over the zonation, a value per voxel: a start which reads it
    // (P's initial concentration, y's start, directly or through an assignment rule of the
    // value 2 c) would start every voxel at the model's c, so it is refused naming the start and
    // c. c's own start (from Vb) gives way to the table and loads, as do the rates reading c.
    let ci = |id: &str| format!("<ci>{id}</ci>");
    let rule = format!(
        r#"<listOfRules><assignmentRule variable="d"><math {MATH}><apply><times/><cn>2</cn>{}</apply></math></assignmentRule>"#,
        ci("c")
    );
    let with_d = |sbml: String| {
        sbml.replace("<listOfRules>", &rule).replace(
            r#"<parameter id="c" value="0.25" constant="true"/>"#,
            r#"<parameter id="c" value="0.25" constant="true"/><parameter id="d" value="0" constant="false"/>"#,
        )
    };
    for (name, starts, read) in [
        ("zonated_concentration", vec![("P", ci("c"))], ("P", "c")),
        ("zonated_state", vec![("y", ci("c"))], ("y", "c")),
        ("zonated_rule", vec![("y", ci("d"))], ("y", "d")),
    ] {
        let assignments: Vec<(&str, &str)> = starts.iter().map(|(s, m)| (*s, m.as_str())).collect();
        let sbml = with_d(with_starts(&initial_assignments(&assignments)));
        let message = refusal(load_inline(name, &sbml, vec![zonated_parameter("c")]));
        let (start, reads) = read;
        assert!(
            message.contains(&format!(
                "the start of '{start}' reads '{reads}', which a cell parameter's table over a map \
                 sets per voxel: the voxel engine starts every voxel from one start"
            )),
            "{name}: {message}"
        );
    }
    let sbml = with_d(with_starts(&initial_assignments(&[("c", &ci("Vb"))])));
    let model = load_inline("zonated_own_start", &sbml, vec![zonated_parameter("c")]).unwrap();
    assert!(matches!(
        model.parameters[0],
        voxel::cells::CellParameterValue::Mapped { .. }
    ));
}

/// The study's parameter `id` at `value`.
fn study_parameter(id: &str, value: f64) -> CellParameter {
    CellParameter {
        id: id.into(),
        value: Coefficient::Constant(value),
        replace: None,
    }
}

#[test]
fn a_study_parameter_an_assignment_rule_sets_is_refused_naming_it() {
    // The parameter c is the target of an assignment rule (c = 2 k): the rule sets it at every
    // point, so the study's value would be dropped without a word. The load refuses it, naming
    // the parameter, its key and the rule.
    let ci = |id: &str| format!("<ci>{id}</ci>");
    let sbml = with_starts("").replace(
        "<listOfRules>",
        &format!(
            r#"<listOfRules><assignmentRule variable="c"><math {MATH}><apply><times/><cn>2</cn>{}</apply></math></assignmentRule>"#,
            ci("k")
        ),
    );
    let sbml = sbml.replace(
        r#"<parameter id="c" value="0.25" constant="true"/>"#,
        r#"<parameter id="c" value="0.25" constant="false"/>"#,
    );
    // The model loads without the study's value of c.
    load_inline("rule_parameter_free", &sbml, Vec::new()).unwrap();
    let parameters = vec![study_parameter("k", 1.0), study_parameter("c", 0.5)];
    let message = refusal(load_inline("rule_parameter", &sbml, parameters));
    assert!(
        message.contains(
            "cells.parameters[1] 'c': an assignment rule of the model sets it at every point, \
             so the study's value would not hold: leave it out of cells.parameters or set the \
             parameters the rule reads"
        ),
        "{message}"
    );
}

#[test]
fn a_study_parameter_the_model_does_not_have_is_refused_naming_it() {
    // The study sets `nope`, which the model does not have, and `y`, a state of the model (of a
    // rate rule), not a parameter: each refused naming the key, as before the study's values
    // were set in the model.
    let sbml = with_starts("");
    for (name, id, what) in [
        (
            "unknown_parameter",
            "nope",
            "the model has no parameter 'nope'",
        ),
        (
            "state_parameter",
            "y",
            "'y' is a state of the model, not a parameter",
        ),
    ] {
        let parameters = vec![study_parameter(id, 0.5)];
        let message = refusal(load_inline(name, &sbml, parameters));
        assert!(
            message.contains(&format!("cells.parameters[0] '{id}': {what}")),
            "{name}: {message}"
        );
    }
}
